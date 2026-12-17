"""New-date evaluation of fixed forecasts and a four-slot lunch risk monitor."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from features import FULL, load
from study import bootstrap, scores, walk

MODELS = ["HAR", "HAR_AM", "Gamma_AM", "Tree_AM", "Tree_full", "Risk", "Contest", "AM"]
K = 4


def mark(panel):
    """At most four stocks per day, ranked relative to each name's own history."""
    x = panel.sort_values(["date", "code"]).copy()
    x["q90"] = x.groupby("code").target.transform(
        lambda s: s.shift().rolling(252).quantile(0.9)
    )
    x = x[x.q90 > 0].copy()
    x["event"] = x.target > x.q90
    for k in MODELS:
        ratio = x[k] / x.q90
        x[k + "_alert"] = (
            ratio.groupby(x.date).rank(ascending=False, method="first") <= K
        )
    return x


def measure(x):
    rows = []
    for k in MODELS:
        flagged = x[k + "_alert"]
        hit = (flagged & x.event).sum()
        vp = x[k] / x.target
        rows.append(
            dict(
                model=k,
                observations=len(x),
                dates=x.date.nunique(),
                events=x.event.sum(),
                alerts=flagged.sum(),
                hits=hit,
                precision=hit / flagged.sum(),
                recall=hit / x.event.sum() if x.event.any() else np.nan,
                base_rate=x.event.mean(),
                variance_ratio=x[k].sum() / x.target.sum(),
                qlike=(1 / vp + np.log(vp) - 1).mean(),
            )
        )
    return pd.DataFrame(rows)


def differences(x):
    rows = []
    for k in ["AM", "HAR_AM", "Tree_AM", "Tree_full", "Gamma_AM"]:
        gap = (x.Risk_alert.astype(int) - x[k + "_alert"].astype(int)) * x.event
        d = gap.groupby(x.date).sum().to_numpy()
        n = x.Risk_alert.groupby(x.date).sum().to_numpy()
        rng = np.random.default_rng(120)
        starts = rng.integers(len(d), size=(3000, (len(d) + 9) // 10))
        i = ((starts[:, :, None] + np.arange(10)) % len(d)).reshape(len(starts), -1)[
            :, : len(d)
        ]
        rows.append(
            [
                k,
                d.sum() / n.sum(),
                *np.quantile(d[i].sum(1) / n[i].sum(1), [0.025, 0.975]),
            ]
        )
    return pd.DataFrame(rows, columns=["baseline", "precision_gain", "lo", "hi"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    z = load(args.data, end="2026-08-01").dropna(subset=FULL).copy()
    if z.target.isna().any():
        raise ValueError(
            "Missing afternoon labels. Keep pending forecasts in the ranking."
        )
    z["target"] = z.target.clip(lower=1)
    df, folds = walk(z, first=2024, last=2026)
    df["AM"] = z.loc[df.index, "am"].clip(lower=1)
    signals = mark(df)
    test = signals[signals.date.dt.year == 2026]
    if len(test) != sum(z.date.dt.year == 2026):
        raise ValueError("Some dates are missing historical quantiles")
    print(test.date.min(), test.date.max(), len(test))
    args.out.mkdir(exist_ok=True, parents=True)
    scores(test).to_csv(args.out / "extension.csv")
    folds.to_csv(args.out / "extension_folds.csv", index=False)
    bootstrap(test).to_csv(args.out / "extension_paired.csv", index=False)
    summary = measure(test)
    print(summary.to_string(index=False))
    monthly = pd.concat(
        [
            measure(x).assign(window=d)
            for d, x in test.groupby(test.date.dt.strftime("%Y-%m"))
        ]
    )
    pd.concat([summary.assign(window="all"), monthly]).to_csv(
        args.out / "alerts.csv", index=False
    )
    differences(test).to_csv(args.out / "alert_delta.csv", index=False)


if __name__ == "__main__":
    main()
