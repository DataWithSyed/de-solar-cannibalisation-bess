"""PV yield profile per kWp built from the national public solar output (a PROXY for one site).

Energy-Charts ``Solar`` is net PUBLIC feed-in. Dividing by installed DC capacity gives a yield that
falls from ~870 to ~640 kWh/kWp/yr over 2019-2025, because self-consumed rooftop output is not in
the public series and its share keeps growing. We therefore keep only the hourly SHAPE and rescale
each calendar year to an ASSUMED specific yield (default 950 kWh/kWp). For the incomplete last year
the target is pro-rated by the average share of annual national output that falls into the covered
part of the year in the complete years.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TZ = "Europe/Berlin"
ASSUMED_YIELD_KWH_PER_KWP = 950.0


def scaled_profile(df: pd.DataFrame, target: float = ASSUMED_YIELD_KWH_PER_KWP) -> pd.Series:
    raw = df["pv_kwh_per_kwp"].clip(lower=0)
    loc = df.index.tz_convert(TZ)
    yr = pd.Index(loc.year)
    sums = raw.groupby(yr.values).sum()
    counts = raw.groupby(yr.values).size()
    full = [y for y in sums.index if counts[y] >= 8760]
    out = raw.copy()
    for y in sums.index:
        m = (yr == y)
        if y in full:
            tgt = target
        else:
            last = loc[m].max()
            shares = []
            for z in full:
                mz = yr == z
                cut = pd.Timestamp(year=z, month=last.month, day=last.day, hour=last.hour, tz=TZ)
                shares.append(raw[mz & (loc <= cut)].sum() / raw[mz].sum())
            tgt = target * float(np.mean(shares))
        out[m] = raw[m] * tgt / sums[y]
    return out.rename("pv")
