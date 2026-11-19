"""Daily dispatch of a merchant PV plant with an optional co-located, PV-charged battery.

Per hour t of one local day (all quantities per kWp of PV, energy in kWh):

    sell_t  : PV sold directly            0 <= sell_t
    ch_t    : PV into the battery         0 <= ch_t <= P
    dis_t   : battery to grid             0 <= dis_t <= P
    sell_t + ch_t <= pv_t                 (the rest is curtailed)
    sell_t + dis_t <= G                   (grid-connection limit)
    soc_t = soc_{t-1} + eta_c ch_t - dis_t / eta_d,   0 <= soc_t <= E,   soc_0 = soc_T = 0
    sum_t dis_t <= cycles_per_day * E

maximise  sum_t price_t (sell_t + dis_t) - wear * dis_t.

The battery charges ONLY from the PV plant (no grid charging; ASSUMED, typical for co-located
"green" storage). The day starts and ends empty (ASSUMED; no inter-day carry-over).
Policies:
* ``must_run``  : all PV sold at any price (no curtailment, no battery);
* ``curtail``   : merchant PV that curtails in negative-price hours (no battery);
* ``pf``        : PV + battery, perfect foresight of the day's prices (upper bound);
* ``naive``     : PV + battery, schedule optimised on yesterday's realised prices (known before the
                  D-1 auction), then the charge/discharge schedule is LOCKED and settled at realised
                  prices; PV that is not charged is sold unless the realised price is negative.
PV output is treated as known (no PV forecast error; ASSUMED).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, identity, vstack

TZ = "Europe/Berlin"


@dataclass(frozen=True)
class Bess:
    power_kw_per_kwp: float = 0.5
    hours: float = 2.0
    eta_rt: float = 0.85           # NREL/TP-6A40-93281 (Cole et al. 2025): 85 % round trip
    wear_eur_per_mwh: float = 0.0  # 0: NREL's 4 % FOM already pays augmentation at ~1 cycle/day
    cycles_per_day: float = 1.0    # ASSUMED warranty-style cap
    grid_kw_per_kwp: float = 1.0   # ASSUMED grid connection = PV DC peak (no export limit binding for PV alone)

    @property
    def energy(self) -> float:
        return self.power_kw_per_kwp * self.hours


def solve_day(price: np.ndarray, pv: np.ndarray, b: Bess) -> dict:
    """LP for one day; returns arrays sell, ch, dis, soc (kWh per kWp) and the objective (EUR per kWp)."""
    price = np.asarray(price, float)
    pv = np.asarray(pv, float)
    n = len(price)
    eta = np.sqrt(b.eta_rt)
    P, E, G = b.power_kw_per_kwp, b.energy, b.grid_kw_per_kwp
    w = b.wear_eur_per_mwh / 1000.0   # EUR per kWh
    p = price / 1000.0                # EUR per kWh
    # variable order: sell(n), ch(n), dis(n), soc(n)
    c = np.concatenate([-p, np.zeros(n), -(p - w), np.zeros(n)])
    I = identity(n, format="csr")
    Z = csr_matrix((n, n))
    A_ub = vstack([hstack([I, I, Z, Z]),             # sell + ch <= pv
                   hstack([I, Z, I, Z]),             # sell + dis <= G
                   csr_matrix(np.concatenate([np.zeros(2 * n), np.ones(n), np.zeros(n)])[None, :])])
    b_ub = np.concatenate([pv, np.full(n, G), [b.cycles_per_day * E]])
    # soc_t - soc_{t-1} - eta ch_t + dis_t / eta = 0 ; soc_{-1} = 0
    D = identity(n, format="csr") - csr_matrix((np.ones(n - 1), (np.arange(1, n), np.arange(n - 1))), shape=(n, n))
    A_eq = vstack([hstack([Z, -eta * I, (1.0 / eta) * I, D]),
                   csr_matrix(np.concatenate([np.zeros(4 * n - 1), [1.0]])[None, :])])
    b_eq = np.zeros(n + 1)
    bounds = [(0, None)] * n + [(0, P)] * n + [(0, P)] * n + [(0, E)] * n
    r = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if r.status != 0:
        raise RuntimeError(r.message)
    x = r.x
    return dict(sell=x[:n], ch=x[n:2 * n], dis=x[2 * n:3 * n], soc=x[3 * n:], obj=-r.fun)


def settle(price: np.ndarray, pv: np.ndarray, ch: np.ndarray, dis: np.ndarray, b: Bess) -> dict:
    """Settle a locked battery schedule at realised prices; residual PV sold unless price < 0."""
    price = np.asarray(price, float) / 1000.0
    room = np.maximum(b.grid_kw_per_kwp - dis, 0.0)
    sell = np.where(price >= 0, np.minimum(np.maximum(pv - ch, 0.0), room), 0.0)
    rev_pv = float(np.sum(price * sell))
    rev_bess = float(np.sum(price * dis) - b.wear_eur_per_mwh / 1000.0 * dis.sum())
    return dict(sell=sell, revenue=rev_pv + rev_bess, rev_direct=rev_pv, rev_bess=rev_bess,
                curtailed=float(np.sum(pv - ch - sell)), discharged=float(dis.sum()))


def day_groups(index: pd.DatetimeIndex):
    loc = index.tz_convert(TZ)
    return pd.Series(np.arange(len(index)), index=loc).groupby(loc.date)


def run_policies(df: pd.DataFrame, pv_col: str, configs: dict) -> pd.DataFrame:
    """Daily results for must_run / curtail and, per battery config, pf and naive.

    ``configs``: name -> Bess. Returns one row per (day, policy) with EUR per kWp and kWh per kWp.
    """
    price = df["price"].to_numpy()
    pv = df[pv_col].to_numpy()
    rows = []
    prev = None
    for day, pos in day_groups(df.index):
        ix = pos.to_numpy()
        p, g = price[ix], pv[ix]
        base = dict(day=pd.Timestamp(day), pv_kwh=float(g.sum()))
        rows.append(dict(base, policy="must_run", revenue=float(np.sum(p * g) / 1000.0),
                         curtailed=0.0, discharged=0.0))
        cur = np.where(p >= 0, g, 0.0)
        rows.append(dict(base, policy="curtail", revenue=float(np.sum(p * cur) / 1000.0),
                         curtailed=float(g.sum() - cur.sum()), discharged=0.0))
        for name, b in configs.items():
            sol = solve_day(p, g, b)
            s = settle(p, g, sol["ch"], sol["dis"], b)
            rows.append(dict(base, policy=f"pf:{name}", revenue=s["revenue"], curtailed=s["curtailed"],
                             discharged=s["discharged"]))
            if prev is not None and len(prev) == len(p):
                fc = prev
            elif prev is not None:  # DST day: map yesterday's prices by local hour-of-day
                fc = np.interp(np.linspace(0, len(prev) - 1, len(p)), np.arange(len(prev)), prev)
            else:
                fc = None
            if fc is not None:
                sf = solve_day(fc, g, b)
                s2 = settle(p, g, sf["ch"], sf["dis"], b)
                rows.append(dict(base, policy=f"naive:{name}", revenue=s2["revenue"], curtailed=s2["curtailed"],
                                 discharged=s2["discharged"]))
        prev = p
    return pd.DataFrame(rows)


def annuity_factor(rate: float, years: int) -> float:
    return rate / (1.0 - (1.0 + rate) ** -years)


def breakeven_capex_per_kwh(extra_rev_eur_per_kwp_yr: float, bess: Bess, rate: float = 0.07, years: int = 15,
                            fixed_om_share: float = 0.04) -> float:
    """Maximum battery capex (EUR per kWh of storage) that the extra annual revenue can repay.

    capex * E * (annuity + fixed O&M share) = extra revenue  (all per kWp of PV). Defaults: 15-y life
    and FOM 4 % of capex per year from NREL/TP-6A40-93281; 7 % real discount rate ASSUMED.
    """
    return extra_rev_eur_per_kwp_yr / (bess.energy * (annuity_factor(rate, years) + fixed_om_share))
