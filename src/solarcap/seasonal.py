"""Seasonal decomposition of the co-located battery uplift, with block-bootstrap CIs.

Works on the daily dispatch results (results/pv_bess_daily.csv.gz) written by
scripts/run_analysis.py. Uplift = battery policy revenue minus the 'curtail' policy
(merchant PV that curtails at negative prices), per kWp.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def daily_uplift(daily: pd.DataFrame, policy: str, base: str = "curtail") -> pd.Series:
    """Daily uplift (EUR/kWp) of `policy` over `base`, indexed by day."""
    piv = daily.pivot_table(index="day", columns="policy", values="revenue", aggfunc="sum")
    out = (piv[policy] - piv[base]).dropna()
    out.index = pd.to_datetime(out.index)
    return out.sort_index()


def block_bootstrap_mean(x: np.ndarray, block: int = 7, n_boot: int = 2000,
                         alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Moving-block bootstrap of the mean. Returns (mean, lo, hi)."""
    x = np.asarray(x, float)
    n = len(x)
    if n == 0:
        return (np.nan, np.nan, np.nan)
    block = max(1, min(block, n))
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n]
    means = x[idx].mean(axis=1)
    return (float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def monthly_decomposition(uplift: pd.Series, block: int = 7, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Per calendar month: mean daily uplift with CI, scaled to EUR/kWp per average month,
    and the share of the annual uplift. Bootstrap blocks are drawn within each month's
    chronologically ordered days (blocks may straddle years; minor)."""
    rows = []
    for m in range(1, 13):
        x = uplift[uplift.index.month == m].to_numpy()
        mean, lo, hi = block_bootstrap_mean(x, block, n_boot, seed=seed + m)
        dim = pd.Timestamp(2023, m, 1).days_in_month
        rows.append({"month": m, "n_days": len(x), "mean_daily": mean, "ci_lo_daily": lo, "ci_hi_daily": hi,
                     "eur_per_kwp_month": mean * dim, "ci_lo_month": lo * dim, "ci_hi_month": hi * dim,
                     "share_positive_days": float((x > 1e-9).mean()) if len(x) else np.nan})
    df = pd.DataFrame(rows)
    df["share_of_annual"] = df["eur_per_kwp_month"] / df["eur_per_kwp_month"].sum()
    return df


def season_shares(df: pd.DataFrame) -> dict[str, float]:
    s = {"Apr-Sep": df.loc[df.month.between(4, 9), "share_of_annual"].sum()}
    s["Oct-Mar"] = 1.0 - s["Apr-Sep"]
    return {k: float(v) for k, v in s.items()}
