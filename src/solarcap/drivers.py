"""What drives solar cannibalisation and negative prices?

* ``ols_hac``: OLS with Newey-West (HAC) standard errors (numpy only).
* ``negative_price_classifier``: logistic model of P(price < 0) from the hour's solar and wind share
  of load, load level, hour-of-day and weekend dummies; trained on early years, tested
  out-of-sample on later years. Uses REALISED generation (explanatory, not an ex-ante forecast).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

TZ = "Europe/Berlin"


def ols_hac(y: np.ndarray, X: np.ndarray, lags: int = 3) -> dict:
    """OLS coefficients with Newey-West (Bartlett) HAC standard errors. ``X`` must include a constant."""
    y, X = np.asarray(y, float), np.asarray(X, float)
    n, k = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    u = y - X @ beta
    xu = X * u[:, None]
    s = xu.T @ xu
    for L in range(1, lags + 1):
        w = 1.0 - L / (lags + 1.0)
        g = xu[L:].T @ xu[:-L]
        s += w * (g + g.T)
    cov = xtx_inv @ s @ xtx_inv
    se = np.sqrt(np.diag(cov))
    r2 = 1.0 - (u @ u) / np.sum((y - y.mean()) ** 2)
    return dict(beta=beta, se=se, t=beta / se, r2=float(r2), n=n, resid=u)


def hourly_features(df: pd.DataFrame) -> pd.DataFrame:
    loc = df.index.tz_convert(TZ)
    f = pd.DataFrame(index=df.index)
    f["solar_share"] = df["solar_mw"] / df["load_mw"]
    f["wind_share"] = df["wind_mw"] / df["load_mw"]
    f["load_gw"] = df["load_mw"] / 1000.0
    f["weekend"] = (loc.dayofweek >= 5).astype(float)
    for h in range(24):
        f[f"h{h:02d}"] = (loc.hour == h).astype(float)
    return f


def negative_price_classifier(df: pd.DataFrame, train_years, test_years) -> dict:
    f = hourly_features(df)
    y = (df["price"] < 0).astype(int).to_numpy()
    yr = df.index.tz_convert(TZ).year
    tr, te = np.isin(yr, list(train_years)), np.isin(yr, list(test_years))
    cols = ["solar_share", "wind_share", "load_gw", "weekend"] + [f"h{h:02d}" for h in range(1, 24)]
    # interaction: renewable share matters more when load is low
    f["res_share"] = f["solar_share"] + f["wind_share"]
    cols.append("res_share")
    X = f[cols].to_numpy()
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
    Xs = (X - mu) / sd
    m = LogisticRegression(max_iter=2000, C=1.0)
    m.fit(Xs[tr], y[tr])
    p = m.predict_proba(Xs)[:, 1]
    base_tr = y[tr].mean()
    out = dict(features=cols, n_train=int(tr.sum()), n_test=int(te.sum()),
               neg_rate_train=float(base_tr), neg_rate_test=float(y[te].mean()),
               auc_test=float(roc_auc_score(y[te], p[te])),
               brier_test=float(brier_score_loss(y[te], p[te])),
               brier_test_climatology=float(brier_score_loss(y[te], np.full(te.sum(), base_tr))),
               predicted_neg_hours_test=float(p[te].sum()), actual_neg_hours_test=int(y[te].sum()),
               coef_std=dict(zip(cols, m.coef_[0].round(4).tolist())))
    out["brier_skill_vs_train_rate"] = 1.0 - out["brier_test"] / out["brier_test_climatology"]
    # same model with only hour/weekend dummies + load (no renewables) -> how much do RES shares add?
    cols0 = ["load_gw", "weekend"] + [f"h{h:02d}" for h in range(1, 24)]
    X0 = f[cols0].to_numpy()
    X0 = (X0 - X0[tr].mean(0)) / (X0[tr].std(0) + 1e-12)
    m0 = LogisticRegression(max_iter=2000).fit(X0[tr], y[tr])
    p0 = m0.predict_proba(X0)[:, 1]
    out["auc_test_no_res"] = float(roc_auc_score(y[te], p0[te]))
    out["brier_test_no_res"] = float(brier_score_loss(y[te], p0[te]))
    # reliability table on the test set
    bins = np.array([0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0])
    b = np.digitize(p[te], bins[1:-1])
    rel = pd.DataFrame(dict(bin=b, p=p[te], y=y[te])).groupby("bin").agg(p_mean=("p", "mean"), y_rate=("y", "mean"),
                                                                           n=("y", "size")).reset_index()
    out["reliability"] = rel
    out["proba"] = pd.Series(p, index=df.index)
    return out
