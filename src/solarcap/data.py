"""Fetch, cache and align real public data from the Energy-Charts API (Fraunhofer ISE).

Sources (all CC BY 4.0 as stated by the API's ``license_info``):
- ``/price?bzn=DE-LU``: day-ahead auction prices (Bundesnetzagentur | SMARD.de / EPEX via Energy-Charts)
- ``/public_power?country=de``: net public generation by type, load and residual load
- ``/installed_power?country=de&time_step=monthly``: installed capacity (Solar DC)

Raw API responses are cached as monthly JSON files under ``data/cache`` (git-ignored);
``scripts/fetch_data.py`` rebuilds them. Everything is resampled to hourly means in UTC.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

API = "https://api.energy-charts.info"
CACHE = Path(__file__).resolve().parents[2] / "data" / "cache"
POWER_COLS = {
    "Solar": "solar_mw",
    "Wind onshore": "wind_on_mw",
    "Wind offshore": "wind_off_mw",
    "Load": "load_mw",
    "Residual load": "residual_mw",
    "Cross border electricity trading": "net_export_mw",
}


def _get(url: str, params: dict, retries: int = 4) -> dict:
    for k in range(retries):
        try:
            r = requests.get(url, params=params, timeout=120)
            r.raise_for_status()
            return r.json()
        except Exception:  # pragma: no cover - network
            if k == retries - 1:
                raise
            time.sleep(5 * (k + 1))
    raise RuntimeError("unreachable")


def month_starts(start: str, end: str) -> list[pd.Timestamp]:
    return list(pd.date_range(pd.Timestamp(start).to_period("M").to_timestamp(), end, freq="MS"))


def fetch_month(kind: str, m0: pd.Timestamp, final_day: pd.Timestamp, refresh: bool = False) -> Path:
    """Fetch one calendar month (or up to ``final_day``) of ``kind`` in {price, power}."""
    CACHE.mkdir(parents=True, exist_ok=True)
    m1 = min(m0 + pd.offsets.MonthEnd(0), final_day)
    path = CACHE / f"{kind}_{m0:%Y-%m}.json"
    complete = m1 == m0 + pd.offsets.MonthEnd(0)
    if path.exists() and complete and not refresh:
        return path
    if kind == "price":
        d = _get(f"{API}/price", {"bzn": "DE-LU", "start": f"{m0:%Y-%m-%d}", "end": f"{m1:%Y-%m-%d}"})
    elif kind == "power":
        d = _get(f"{API}/public_power", {"country": "de", "start": f"{m0:%Y-%m-%d}", "end": f"{m1:%Y-%m-%d}"})
    else:
        raise ValueError(kind)
    path.write_text(json.dumps(d))
    return path


def fetch_installed(refresh: bool = False) -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / "installed_monthly.json"
    if not path.exists() or refresh:
        d = _get(f"{API}/installed_power",
                 {"country": "de", "time_step": "monthly", "installation_decommission": "false"})
        path.write_text(json.dumps(d))
    return path


def _price_frame(d: dict) -> pd.Series:
    idx = pd.to_datetime(np.asarray(d["unix_seconds"], dtype="int64"), unit="s", utc=True)
    return pd.Series(np.asarray(d["price"], dtype=float), index=idx, name="price")


def _power_frame(d: dict) -> pd.DataFrame:
    idx = pd.to_datetime(np.asarray(d["unix_seconds"], dtype="int64"), unit="s", utc=True)
    out = {}
    for p in d["production_types"]:
        name = p["name"][0] if isinstance(p["name"], list) else p["name"]
        if name in POWER_COLS:
            out[POWER_COLS[name]] = np.asarray([np.nan if v is None else v for v in p["data"]], dtype=float)
    return pd.DataFrame(out, index=idx)


def to_hourly(x):
    """Hourly mean (handles the 15-min MTU used for DA prices since 1 Oct 2025)."""
    return x.resample("1h").mean()


def load_installed_solar() -> pd.Series:
    """Monthly installed Solar DC (GW) indexed by month start (UTC)."""
    d = json.loads(fetch_installed().read_text())
    t = pd.to_datetime(d["time"], format="%m.%Y").tz_localize("UTC")
    for p in d["production_types"]:
        if p["name"] == "Solar DC":
            return pd.Series(np.asarray(p["data"], dtype=float), index=t, name="solar_dc_gw").dropna()
    raise KeyError("Solar DC not found")


def build_panel(start: str = "2019-01-01", end: str = "2026-11-17", refresh: bool = False) -> pd.DataFrame:
    """Hourly UTC panel: price, generation/load and per-kWp PV yield proxy."""
    final_day = pd.Timestamp(end)
    prices, powers = [], []
    for m0 in month_starts(start, end):
        prices.append(_price_frame(json.loads(fetch_month("price", m0, final_day, refresh).read_text())))
        powers.append(_power_frame(json.loads(fetch_month("power", m0, final_day, refresh).read_text())))
    p = to_hourly(pd.concat(prices).sort_index())
    p = p[~p.index.duplicated()]
    w = to_hourly(pd.concat(powers).sort_index())
    w = w[~w.index.duplicated()]
    df = w.join(p, how="inner")
    lo = pd.Timestamp(start, tz="Europe/Berlin").tz_convert("UTC")
    hi = (pd.Timestamp(end, tz="Europe/Berlin") + pd.Timedelta(days=1)).tz_convert("UTC")
    df = df[(df.index >= lo) & (df.index < hi)]
    inst = load_installed_solar()
    # interpolate monthly installed capacity to hourly (linear in time between month starts)
    inst_h = inst.reindex(inst.index.union(df.index)).interpolate("time").reindex(df.index).ffill().bfill()
    df["solar_dc_gw"] = inst_h
    # PV yield proxy: national solar output per installed DC kW (kWh per kWp per hour)
    df["pv_kwh_per_kwp"] = (df["solar_mw"] / 1000.0) / df["solar_dc_gw"]
    df["wind_mw"] = df["wind_on_mw"] + df["wind_off_mw"]
    return df


def quality_report(df: pd.DataFrame) -> dict:
    return {
        "rows": int(len(df)),
        "start_utc": str(df.index.min()),
        "end_utc": str(df.index.max()),
        "missing_price_h": int(df["price"].isna().sum()),
        "missing_solar_h": int(df["solar_mw"].isna().sum()),
        "missing_load_h": int(df["load_mw"].isna().sum()),
    }
