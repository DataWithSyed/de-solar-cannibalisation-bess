"""Seasonal decomposition of battery uplift with bootstrap CIs -> results/ + figures/03_seasonal_uplift.png.

Uses results/pv_bess_daily.csv.gz (from run_analysis.py); no new data fetch needed.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from solarcap.seasonal import daily_uplift, monthly_decomposition, season_shares  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figures"
daily = pd.read_csv(RES / "pv_bess_daily.csv.gz")
PERIODS = {"2019-2023": (2019, 2023), "2024-2026YTD": (2024, 2026)}
CONFIGS = ["0.5 kW x 2 h", "0.5 kW x 4 h"]

tables, key = [], {}
for cfg in CONFIGS:
    for pol in ["naive", "pf"]:
        up = daily_uplift(daily, f"{pol}:{cfg}")
        for pname, (a, b) in PERIODS.items():
            u = up[(up.index.year >= a) & (up.index.year <= b)]
            df = monthly_decomposition(u, block=7, n_boot=2000)
            df.insert(0, "period", pname); df.insert(0, "policy", pol); df.insert(0, "config", cfg)
            tables.append(df)
            if pol == "naive":
                k = f"{cfg}|{pname}"
                pk = df.loc[df.eur_per_kwp_month.idxmax()]
                lo = df.loc[df.eur_per_kwp_month.idxmin()]
                key[k] = {"annual_eur_per_kwp_sum_of_months": round(df.eur_per_kwp_month.sum(), 2),
                          "season_share": {s: round(v, 3) for s, v in season_shares(df).items()},
                          "peak_month": int(pk.month), "peak_eur_per_kwp": round(pk.eur_per_kwp_month, 2),
                          "peak_ci": [round(pk.ci_lo_month, 2), round(pk.ci_hi_month, 2)],
                          "min_month": int(lo.month), "min_eur_per_kwp": round(lo.eur_per_kwp_month, 2),
                          "dec_jan_eur_per_kwp": round(df.loc[df.month.isin([12, 1]), "eur_per_kwp_month"].sum(), 2)}
out = pd.concat(tables, ignore_index=True)
# ex-ante capture of perfect-foresight uplift by month
piv = out.pivot_table(index=["config", "period", "month"], columns="policy", values="eur_per_kwp_month").reset_index()
piv["naive_over_pf"] = piv["naive"] / piv["pf"]
out = out.merge(piv[["config", "period", "month", "naive_over_pf"]], on=["config", "period", "month"])
out.round(5).to_csv(RES / "seasonal_uplift.csv", index=False)
for cfg in CONFIGS:
    p = piv[(piv.config == cfg) & (piv.period == "2024-2026YTD")].set_index("month").naive_over_pf
    key[f"{cfg}|2024-2026YTD"]["naive_over_pf_min_month"] = [int(p.idxmin()), round(float(p.min()), 3)]
    key[f"{cfg}|2024-2026YTD"]["naive_over_pf_max_month"] = [int(p.idxmax()), round(float(p.max()), 3)]
(RES / "seasonal_key_numbers.json").write_text(json.dumps(key, indent=2))
print(json.dumps(key, indent=2))

months = list("JFMAMJJASOND")
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for i, cfg in enumerate(CONFIGS):
    a = ax[i]
    for j, (pname, col) in enumerate([("2019-2023", "tab:gray"), ("2024-2026YTD", "tab:orange")]):
        d = out[(out.config == cfg) & (out.policy == "naive") & (out.period == pname)].sort_values("month")
        x = d.month + (j - 0.5) * 0.38
        a.bar(x, d.eur_per_kwp_month, width=0.38, color=col, label=f"{pname} (ex-ante)")
        a.errorbar(x, d.eur_per_kwp_month, yerr=[d.eur_per_kwp_month - d.ci_lo_month, d.ci_hi_month - d.eur_per_kwp_month],
                   fmt="none", ecolor="k", capsize=2, lw=0.8)
    a.set_xticks(range(1, 13)); a.set_xticklabels(months)
    a.set_ylabel("Battery uplift over curtail (EUR/kWp per month)")
    a.set_title(f"PV + {cfg} battery: uplift by calendar month (95% block-bootstrap CI)")
    a.grid(axis="y", alpha=0.3); a.legend()
fig.tight_layout()
fig.savefig(FIG / "03_seasonal_uplift.png", dpi=130)
