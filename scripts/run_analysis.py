#!/usr/bin/env python
"""Full analysis: capture rates, negative-price drivers, PV + co-located BESS value.

Needs data/cache/panel_hourly.pkl (python scripts/fetch_data.py). Writes results/ and figures/.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from solarcap.dispatch import Bess, breakeven_capex_per_kwh, run_policies  # noqa: E402
from solarcap.drivers import negative_price_classifier, ols_hac  # noqa: E402
from solarcap.metrics import monthly_table, neg_hours_by_hour_of_day, yearly_table  # noqa: E402
from solarcap.pv import ASSUMED_YIELD_KWH_PER_KWP, scaled_profile  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figures"
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
CONFIGS = {"0.25 kW x 2 h": Bess(0.25, 2.0), "0.5 kW x 2 h": Bess(0.5, 2.0),
           "0.25 kW x 4 h": Bess(0.25, 4.0), "0.5 kW x 4 h": Bess(0.5, 4.0)}
# Sourced cost references, NREL/TP-6A40-93281 (Cole, Ramasamy & Turan 2025, 2024 USD), converted at the
# ECB 2024 average 1.0824 USD/EUR: complete 4-h system, mid projection for 2026 = 308 USD/kWh (Table 2);
# Li-ion battery cabinets alone 210 USD/kWh in 2024 (Fig. 1) x mid index 0.92 for 2026. US costs.
USD_PER_EUR = 1.0824
SYSTEM4H_EUR_PER_KWH = 308 / USD_PER_EUR
CABINET_EUR_PER_KWH = 210 * 0.92 / USD_PER_EUR
RATE, LIFE, FOM = 0.07, 15, 0.04   # 7 % real ASSUMED; 15 y and FOM 4 %/yr from NREL

t0 = time.time()
df = pd.read_pickle(ROOT / "data" / "cache" / "panel_hourly.pkl")
key = {}

# ---------------------------------------------------------------- 1. capture rates & negatives
yt = yearly_table(df)
yt.round(4).to_csv(RES / "yearly_capture_negative.csv", index=False)
print(yt.round(3).to_string(index=False))
mt = monthly_table(df)
mt.round(4).to_csv(RES / "monthly_value_factor.csv", index=False)
hod = neg_hours_by_hour_of_day(df, [2019, 2022, 2024, 2025, 2026])
hod.round(4).to_csv(RES / "negative_share_by_hour.csv")

# ---------------------------------------------------------------- 2. cannibalisation regression
# monthly solar value factor on solar share of load, with calendar-month dummies (seasonality)
# and a linear trend; HAC(3) standard errors. April-September only (solar matters most there).
mt["mon"] = mt.month.str[-2:].astype(int)
sm = mt[mt.mon.between(4, 9)].reset_index(drop=True)
X = np.column_stack([np.ones(len(sm)), sm.solar_share_load * 100, sm.wind_share_load * 100]
                    + [(sm.mon == k).astype(float) for k in range(5, 10)])
reg = ols_hac(sm.solar_vf.to_numpy(), X, lags=3)
key["vf_regression"] = dict(sample="Apr-Sep months 2019-2026", n=reg["n"], r2=reg["r2"],
                            vf_per_pp_solar_share=float(reg["beta"][1]), se=float(reg["se"][1]),
                            t=float(reg["t"][1]), vf_per_pp_wind_share=float(reg["beta"][2]),
                            se_wind=float(reg["se"][2]))
print("VF regression", key["vf_regression"])

# ---------------------------------------------------------------- 3. negative-price classifier
clf = negative_price_classifier(df, train_years=range(2019, 2024), test_years=[2024, 2025, 2026])
key["neg_classifier"] = {k: v for k, v in clf.items() if k not in ("reliability", "proba")}
clf["reliability"].round(4).to_csv(RES / "neg_classifier_reliability.csv", index=False)
print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in key["neg_classifier"].items() if k != "coef_std"})

# ---------------------------------------------------------------- 4. PV + BESS dispatch
df["pv"] = scaled_profile(df)
daily = run_policies(df, "pv", CONFIGS)
daily["year"] = pd.DatetimeIndex(daily.day).year
daily.round({"revenue": 5, "pv_kwh": 5, "curtailed": 5, "discharged": 5}).to_csv(RES / "pv_bess_daily.csv.gz", index=False)
ann = daily.groupby(["year", "policy"]).agg(revenue=("revenue", "sum"), pv_kwh=("pv_kwh", "sum"),
                                             curtailed=("curtailed", "sum"), discharged=("discharged", "sum"),
                                             days=("day", "size")).reset_index()
ann["eur_per_mwh_pv"] = ann.revenue / ann.pv_kwh * 1000.0
cur = ann[ann.policy == "curtail"].set_index("year")
ann["uplift_vs_curtail_eur_per_kwp"] = ann.revenue - ann.year.map(cur.revenue)
ann.round(4).to_csv(RES / "pv_bess_annual.csv", index=False)

rows = []
for name, b in CONFIGS.items():
    for pol in ("pf", "naive"):
        sub = ann[ann.policy == f"{pol}:{name}"].set_index("year")
        for period, years in (("2019-2023", range(2019, 2024)), ("2024-2026YTD", range(2024, 2027)),
                              ("2025", [2025])):
            ys = [y for y in years if y in sub.index]
            # per-year uplift; the incomplete 2026 is scaled to a full year by the share of the
            # ASSUMED annual PV yield already produced (~97 %), not by days, because the missing
            # weeks are low-PV winter weeks
            up = []
            for y in ys:
                u = sub.loc[y, "uplift_vs_curtail_eur_per_kwp"]
                if sub.loc[y, "days"] < 365:
                    u = u * ASSUMED_YIELD_KWH_PER_KWP / sub.loc[y, "pv_kwh"]
                up.append(u)
            u = float(np.mean(up))
            rows.append(dict(config=name, policy=pol, period=period, uplift_eur_per_kwp_yr=u,
                             uplift_eur_per_kw_bess_yr=u / b.power_kw_per_kwp,
                             breakeven_capex_eur_per_kwh=breakeven_capex_per_kwh(u, b, RATE, LIFE, FOM)))
be = pd.DataFrame(rows)
be.round(3).to_csv(RES / "bess_breakeven.csv", index=False)
print(be.round(2).to_string(index=False))

# capture price summary table
piv = ann.pivot(index="year", columns="policy", values="eur_per_mwh_pv")
piv.round(2).to_csv(RES / "pv_capture_by_policy.csv")
print(piv.round(1).to_string())

key.update(
    window=dict(start=str(df.index.min()), end=str(df.index.max()), hours=int(len(df))),
    yearly={int(r.year): dict(baseload=r.baseload, solar_capture=r.solar_capture, solar_vf=r.solar_vf,
                              wind_vf=r.wind_vf, neg_hours=r.neg_hours, solar_share_load=r.solar_share_load,
                              solar_gen_in_neg_hours_share=r.solar_gen_in_neg_hours_share)
            for r in yt.itertuples()},
    pv_assumed_yield_kwh_per_kwp=ASSUMED_YIELD_KWH_PER_KWP,
    cabinet_eur_per_kwh_nrel=CABINET_EUR_PER_KWH, system4h_eur_per_kwh_nrel=SYSTEM4H_EUR_PER_KWH, rate=RATE, life_years=LIFE, fixed_om_share=FOM,
    breakeven=be.to_dict(orient="records"),
    capture_by_policy={int(y): {k: float(v) for k, v in r.items() if pd.notna(v)} for y, r in piv.iterrows()},
)
(RES / "key_numbers.json").write_text(json.dumps(key, indent=2, default=float))

# ---------------------------------------------------------------- figures
fig, ax = plt.subplots(2, 2, figsize=(13, 9))
a = ax[0, 0]
a.plot(yt.year, yt.solar_vf, "o-", c="orange", label="solar value factor")
a.plot(yt.year, yt.wind_vf, "s-", c="tab:blue", label="wind value factor")
a.set(ylabel="capture price / baseload", title="DE-LU value factors (2026 = YTD)")
a2 = a.twinx()
a2.bar(yt.year, yt.neg_hours, alpha=0.25, color="tab:red", label="negative-price hours")
a2.set_ylabel("hours with price < 0")
a.legend(loc="lower left")
a2.legend(loc="center left")
a = ax[0, 1]
a.scatter(sm.solar_share_load * 100, sm.solar_vf, c=sm.month.str[:4].astype(int), cmap="viridis")
a.set(xlabel="monthly solar output / load [%]", ylabel="monthly solar value factor",
      title=f"Cannibalisation (Apr-Sep): {reg['beta'][1]:.3f} VF per pp (HAC t {reg['t'][1]:.1f})")
sc = a.collections[0]
fig.colorbar(sc, ax=a, label="year")
a = ax[1, 0]
for y in hod.columns:
    a.plot(hod.index, hod[y] * 100, label=str(y))
a.set(xlabel="hour of day (Europe/Berlin)", ylabel="share of hours with price < 0 [%]",
      title="Negative prices move into the solar peak")
a.legend()
a = ax[1, 1]
for pol, st in (("must_run", "k--"), ("curtail", "k-"), ("naive:0.5 kW x 2 h", "g-"), ("pf:0.5 kW x 2 h", "g:"),
                ("naive:0.5 kW x 4 h", "b-")):
    a.plot(piv.index, piv[pol], st, marker="o", label=pol.replace("naive:", "BESS ex-ante ").replace("pf:", "BESS perfect "))
a.plot(yt.year, yt.baseload, "r-", alpha=0.4, label="baseload price")
a.set(ylabel="EUR per MWh of PV output", title="PV revenue per MWh produced (per kWp: 0.5 kW BESS)")
a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "01_overview.png", dpi=130)

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for name in CONFIGS:
    s = ann[ann.policy == f"naive:{name}"]
    ax[0].plot(s.year, s.uplift_vs_curtail_eur_per_kwp, marker="o", label=name)
ax[0].set(ylabel="EUR per kWp PV per year", title="BESS uplift vs curtailing merchant PV (ex-ante, 2026 YTD)")
ax[0].legend()
b2 = be[(be.policy == "naive")]
for i, per in enumerate(["2019-2023", "2024-2026YTD", "2025"]):
    s = b2[b2.period == per]
    ax[1].bar(np.arange(len(s)) + i * 0.27, s.breakeven_capex_eur_per_kwh, width=0.27, label=per)
ax[1].axhline(SYSTEM4H_EUR_PER_KWH, color="k", ls="-", label=f"NREL 2026 mid, complete 4-h system {SYSTEM4H_EUR_PER_KWH:.0f} EUR/kWh")
ax[1].axhline(CABINET_EUR_PER_KWH, color="k", ls="--", label=f"NREL 2026 cabinets only {CABINET_EUR_PER_KWH:.0f} EUR/kWh")
ax[1].set_xticks(np.arange(len(CONFIGS)) + 0.27, list(CONFIGS), fontsize=8)
ax[1].set(ylabel="break-even capex [EUR/kWh]", title="Capex the ex-ante uplift can repay (7 % real, 15 y, FOM 4 %/yr)")
ax[1].set_ylim(0, 340)
ax[1].legend(fontsize=8, loc="upper right", ncol=2)
fig.tight_layout()
fig.savefig(FIG / "02_bess_value.png", dpi=130)
print(f"done {time.time()-t0:.0f}s")
