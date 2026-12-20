import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from solarcap.data import _power_frame, _price_frame, to_hourly  # noqa: E402
from solarcap.dispatch import Bess, annuity_factor, breakeven_capex_per_kwh, run_policies, settle, solve_day  # noqa: E402
from solarcap.drivers import ols_hac  # noqa: E402
from solarcap.metrics import capture_price, value_factor, yearly_table  # noqa: E402
from solarcap.pv import scaled_profile  # noqa: E402


def _day(price, pv):
    return np.asarray(price, float), np.asarray(pv, float)


def test_capture_price_and_value_factor():
    p = pd.Series([10.0, 50.0, 90.0, 50.0])
    g = pd.Series([0.0, 1.0, 0.0, 3.0])
    assert capture_price(p, g) == pytest.approx(50.0)
    assert value_factor(p, g) == pytest.approx(1.0)
    g2 = pd.Series([1.0, 0.0, 0.0, 0.0])
    assert value_factor(p, g2) == pytest.approx(10.0 / 50.0)


def test_quarter_hour_prices_resample_to_hourly_mean():
    t0 = 1_760_000_400  # arbitrary epoch on an hour boundary
    t0 -= t0 % 3600
    d = {"unix_seconds": [t0 + 900 * k for k in range(8)], "price": [0, 4, 8, 12, 1, 1, 1, 1]}
    h = to_hourly(_price_frame(d))
    assert list(h.round(6)) == [6.0, 1.0]
    pw = {"unix_seconds": [t0, t0 + 3600],
          "production_types": [{"name": "Solar", "data": [5.0, None]}, {"name": "Load", "data": [50.0, 60.0]}]}
    f = _power_frame(pw)
    assert f["solar_mw"].isna().iloc[1] and f["load_mw"].iloc[0] == 50.0


def test_lp_shifts_pv_from_negative_noon_to_evening_peak():
    price, pv = _day([20, -30, -30, 100], [0.0, 0.6, 0.6, 0.0])
    b = Bess(power_kw_per_kwp=0.5, hours=2.0, eta_rt=0.81, wear_eur_per_mwh=0.0)
    sol = solve_day(price, pv, b)
    assert np.all(sol["sell"][1:3] < 1e-9)            # never sells into negative prices
    # one evening hour at 0.5 kW -> charge only what can be discharged: 0.5 / eta_rt
    assert sol["ch"][1:3].sum() == pytest.approx(0.5 / 0.81, abs=1e-6)
    assert sol["dis"][3] == pytest.approx(0.5, abs=1e-6)          # power limit binds
    # objective = 100 EUR/MWh * discharged kWh / 1000
    assert sol["obj"] == pytest.approx(0.1 * sol["dis"].sum(), rel=1e-6)
    assert sol["soc"][-1] == pytest.approx(0.0, abs=1e-9)


def test_lp_respects_grid_limit_cycle_cap_and_efficiency():
    n = 24
    price = np.r_[np.full(12, 10.0), np.full(12, 200.0)]
    pv = np.r_[np.zeros(6), np.full(6, 1.0), np.full(6, 0.3), np.zeros(6)]
    b = Bess(power_kw_per_kwp=1.0, hours=2.0, eta_rt=0.81, grid_kw_per_kwp=0.8)
    s = solve_day(price, pv, b)
    assert np.all(s["sell"] + s["dis"] <= 0.8 + 1e-7)
    assert s["dis"].sum() <= b.cycles_per_day * b.energy + 1e-7
    # energy balance: discharge = eta * charge (sqrt split both ways)
    assert s["dis"].sum() == pytest.approx(0.81 * s["ch"].sum(), rel=1e-6)
    assert len(s["sell"]) == n


def test_settle_never_sells_negative_and_matches_lp_under_perfect_forecast():
    price, pv = _day([20, -30, 40, 100], [0.2, 0.6, 0.5, 0.0])
    b = Bess(0.5, 2.0)
    sol = solve_day(price, pv, b)
    st = settle(price, pv, sol["ch"], sol["dis"], b)
    assert st["revenue"] == pytest.approx(sol["obj"], rel=1e-6)
    assert st["sell"][1] == 0.0


def test_run_policies_ordering_on_synthetic_days():
    idx = pd.date_range("2025-06-01", periods=72, freq="h", tz="Europe/Berlin").tz_convert("UTC")
    hod = np.tile(np.arange(24), 3)
    price = np.where((hod >= 10) & (hod <= 15), -5.0, 80.0) + np.where(hod >= 19, 60.0, 0.0)
    pv = np.clip(np.sin((hod - 6) / 14 * np.pi), 0, None) * 0.7
    df = pd.DataFrame({"price": price, "pv": pv}, index=idx)
    out = run_policies(df, "pv", {"b": Bess(0.5, 2.0)})
    tot = out.groupby("policy").revenue.sum()
    assert tot["curtail"] >= tot["must_run"]
    assert tot["pf:b"] >= tot["curtail"]
    # naive uses yesterday's prices; identical days -> equal to perfect foresight on days 2-3
    d23 = out[out.day > out.day.min()].groupby("policy").revenue.sum()
    assert d23["naive:b"] == pytest.approx(d23["pf:b"], rel=1e-6)


def test_breakeven_and_annuity():
    assert annuity_factor(0.07, 15) == pytest.approx(0.1097946, rel=1e-5)
    b = Bess(0.5, 2.0)
    be = breakeven_capex_per_kwh(30.0, b, 0.07, 15, 0.04)
    assert be * b.energy * (annuity_factor(0.07, 15) + 0.04) == pytest.approx(30.0)


def test_ols_hac_recovers_slope():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, 400)
    y = 1.0 - 0.03 * x + rng.normal(0, 0.05, 400)
    r = ols_hac(y, np.column_stack([np.ones_like(x), x]), lags=3)
    assert r["beta"][1] == pytest.approx(-0.03, abs=0.003)
    assert abs(r["t"][1]) > 20


def test_scaled_profile_hits_target_yield_and_prorates_partial_year():
    idx = pd.date_range("2023-01-01", "2024-06-30 23:00", freq="h", tz="Europe/Berlin").tz_convert("UTC")
    hod = idx.tz_convert("Europe/Berlin").hour
    raw = np.clip(np.sin((hod - 6) / 12 * np.pi), 0, None) * 0.3
    df = pd.DataFrame({"pv_kwh_per_kwp": raw}, index=idx)
    pv = scaled_profile(df, target=950.0)
    yr = idx.tz_convert("Europe/Berlin").year
    assert pv[yr == 2023].sum() == pytest.approx(950.0, rel=1e-9)
    # half of a flat-shaped year -> about half the target
    assert pv[yr == 2024].sum() == pytest.approx(950.0 * 181 / 365, rel=0.01)


def test_yearly_table_counts_negative_hours():
    idx = pd.date_range("2025-01-01", periods=48, freq="h", tz="UTC")
    df = pd.DataFrame({"price": np.r_[np.full(10, -1.0), np.full(38, 50.0)], "solar_mw": 1000.0 + np.arange(48),
                       "wind_mw": 500.0, "load_mw": 50_000.0, "solar_dc_gw": 100.0}, index=idx)
    t = yearly_table(df)
    assert int(t.neg_hours.sum()) == 10

# --- seasonal decomposition -------------------------------------------------
from solarcap.seasonal import block_bootstrap_mean, daily_uplift, monthly_decomposition, season_shares  # noqa: E402


def test_daily_uplift_is_policy_minus_curtail():
    d = pd.DataFrame({"day": ["2024-06-01"] * 2 + ["2024-06-02"] * 2,
                      "policy": ["curtail", "naive:x", "curtail", "naive:x"],
                      "revenue": [1.0, 1.5, 2.0, 1.8]})
    u = daily_uplift(d, "naive:x")
    assert list(u.round(6)) == [0.5, -0.2]


def test_block_bootstrap_constant_and_coverage():
    m, lo, hi = block_bootstrap_mean(np.full(30, 2.0))
    assert m == pytest.approx(2.0) and lo == pytest.approx(2.0) and hi == pytest.approx(2.0)
    x = np.random.default_rng(1).normal(5.0, 1.0, 400)
    m, lo, hi = block_bootstrap_mean(x, block=7, n_boot=1000)
    assert lo < m < hi and 0.1 < hi - lo < 0.35  # iid se=0.05 -> width ~0.2


def test_monthly_decomposition_shares_sum_to_one():
    idx = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    u = pd.Series(np.where(idx.month.isin(range(4, 10)), 0.3, 0.1), index=idx)
    df = monthly_decomposition(u, n_boot=200)
    assert len(df) == 12 and df.share_of_annual.sum() == pytest.approx(1.0)
    assert df.loc[df.month == 6, "eur_per_kwp_month"].item() == pytest.approx(9.0)
    s = season_shares(df)
    assert s["Apr-Sep"] + s["Oct-Mar"] == pytest.approx(1.0) and s["Apr-Sep"] > 0.7
