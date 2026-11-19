"""Capture prices, value factors and negative-price statistics."""
from __future__ import annotations

import numpy as np
import pandas as pd

TZ = "Europe/Berlin"


def local_year(idx: pd.DatetimeIndex) -> pd.Index:
    return idx.tz_convert(TZ).year


def capture_price(price: pd.Series, gen: pd.Series) -> float:
    """Generation-weighted average price (EUR/MWh)."""
    w = gen.clip(lower=0)
    return float((price * w).sum() / w.sum())


def value_factor(price: pd.Series, gen: pd.Series) -> float:
    """Capture price / time-weighted baseload price."""
    return capture_price(price, gen) / float(price.mean())


def yearly_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for y, g in df.groupby(local_year(df.index)):
        neg = g["price"] < 0
        rows.append(dict(
            year=int(y), hours=len(g), baseload=g["price"].mean(),
            solar_capture=capture_price(g["price"], g["solar_mw"]),
            wind_capture=capture_price(g["price"], g["wind_mw"]),
            solar_vf=value_factor(g["price"], g["solar_mw"]),
            wind_vf=value_factor(g["price"], g["wind_mw"]),
            neg_hours=int(neg.sum()), zero_or_neg_hours=int((g["price"] <= 0).sum()),
            neg_hours_daylight=int((neg & (g["solar_mw"] > 1000)).sum()),
            mean_neg_price=float(g.loc[neg, "price"].mean()) if neg.any() else np.nan,
            solar_twh=g["solar_mw"].sum() / 1e6, load_twh=g["load_mw"].sum() / 1e6,
            solar_share_load=g["solar_mw"].sum() / g["load_mw"].sum(),
            solar_dc_gw_end=float(g["solar_dc_gw"].iloc[-1]),
            solar_gen_in_neg_hours_share=float(g.loc[neg, "solar_mw"].sum() / g["solar_mw"].sum()),
        ))
    return pd.DataFrame(rows)


def monthly_table(df: pd.DataFrame) -> pd.DataFrame:
    loc = df.index.tz_convert(TZ)
    key = pd.PeriodIndex(loc.tz_localize(None), freq="M")
    rows = []
    for m, g in df.groupby(key):
        rows.append(dict(month=str(m), baseload=g["price"].mean(),
                         solar_vf=value_factor(g["price"], g["solar_mw"]),
                         solar_share_load=g["solar_mw"].sum() / g["load_mw"].sum(),
                         wind_share_load=g["wind_mw"].sum() / g["load_mw"].sum(),
                         neg_hours=int((g["price"] < 0).sum()), hours=len(g)))
    return pd.DataFrame(rows)


def neg_hours_by_hour_of_day(df: pd.DataFrame, years) -> pd.DataFrame:
    loc = df.index.tz_convert(TZ)
    out = {}
    for y in years:
        m = loc.year == y
        g = df[m]
        out[y] = (g["price"] < 0).groupby(loc[m].hour).mean()
    return pd.DataFrame(out)
