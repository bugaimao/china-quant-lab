"""Forecast threshold exceedance probabilities and allocate fixed lunch alert slots."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import FULL, NOW

QUOTA = 4
BASES = ["AM", "Tree_AM", "Tree_full", "Risk"]
MODELS = BASES + ["Core", "Direct"]
PROB = ["History", "Risk", "Core", "Direct"]
SMALL = [f"rel_{name}" for name in NOW]
PATH = ["rel_am1", "rel_last", "price_range", "signed_return", "abs_return"]
CONTEXT = [
    "log_threshold",
    "down",
    "jump",
    "volume_shock",
    "am_shock",
    "market",
    "market_shock",
    "relative",
    "dispersion",
    "weekday",
    "rate22",
    "rate63",
]
DIRECT = SMALL + PATH + CONTEXT


def prepare(panel):
    """Build causal predictors. Current target may be NaN at live prediction time."""
    z = panel.dropna(subset=FULL).sort_values(["date", "code"]).copy()
    if z.duplicated(["code", "date"]).any() or not z.index.is_unique:
        raise ValueError("One row per security and date, unique index required")
    z["target"] = z.target.clip(lower=1)
    z["q90"] = z.groupby("code").target.transform(
        lambda x: x.shift().rolling(252).quantile(0.90)
    )
    z["event"] = (
        (z.target > z.q90).astype(float).where(z.target.notna() & z.q90.notna())
    )
    for days in [22, 63]:
        z[f"rate{days}"] = z.groupby("code").event.transform(
            lambda x, n=days: x.shift().rolling(n).mean()
        )
    for name in [*NOW, "am1", "last"]:
        z[f"rel_{name}"] = np.log((z[name] + 1) / (z.q90 + 1))
    z["log_threshold"] = np.log1p(z.q90)
    z["price_range"] = np.log1p(z["range"] / np.sqrt(z.q90))
    z["signed_return"] = np.arcsinh(z.drift / np.sqrt(z.q90))
    z["abs_return"] = z.signed_return.abs()
    for key in ["volume_shock", "am_shock", "market", "relative", "dispersion"]:
        z[key] = np.log1p(z[key])
    z["History"] = z.rate63
    return z


def rank_slots(df, score, k=QUOTA):
    """Return a boolean mask. Resolve exact ties deterministically by security code."""
    if k <= 0 or df.duplicated(["date", "code"]).any() or not df.index.is_unique:
        raise ValueError("Invalid quota or repeated security")
    rows = df[["date", "code"]].assign(score=score).sort_values(["date", "code"])
    if not np.isfinite(rows.score).all():
        raise ValueError("Non-finite score")
    rank = rows.groupby("date").score.rank(ascending=False, method="first")
    return (rank <= k).reindex(df.index)


def model():
    return make_pipeline(
        StandardScaler(), LogisticRegression(C=1.0, max_iter=500, tol=1e-8)
    )


def fit(train, columns=DIRECT):
    if train.event.isna().any():
        raise ValueError("Unobserved training outcome")
    return model().fit(train[columns], train.event.to_numpy())


def queue(estimator, eligible, k=QUOTA):
    """Return a ranked monitor for all eligible stocks, including unfunded slots."""
    if eligible.empty:
        raise ValueError("No eligible names")
    x = eligible[["date", "code", "q90"]].copy()
    x["probability"] = estimator.predict_proba(eligible[DIRECT])[:, 1]
    x["alert"] = rank_slots(x, x.probability, k)
    return x.sort_values(["date", "probability", "code"], ascending=[True, False, True])


def replay(panel, day):
    """Score a noon panel after fitting on prior calendar years, as in historical folds."""
    d = pd.Timestamp(day).normalize()
    z = prepare(panel[panel.date <= d])
    current = z[z.date == d]
    if current[DIRECT].isna().any().any():
        raise ValueError("Insufficient lagged history")
    train = z[z.date.dt.year < d.year].dropna(subset=DIRECT)
    return queue(fit(train), current)
