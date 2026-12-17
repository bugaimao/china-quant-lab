"""Compare pre-specified lunch alert rules on identical annual forward folds."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from threadpoolctl import threadpool_limits

from features import FULL, load
from monitor import (
    BASES,
    DIRECT,
    MODELS,
    PROB,
    QUOTA,
    SMALL,
    fit,
    model,
    prepare,
    queue,
    rank_slots,
)
from study import walk


def evaluate(panel):
    raw = panel.dropna(subset=FULL).copy()
    if raw.target.isna().any():
        raise ValueError("Unscored afternoons must stay in the ranking")
    raw["target"] = raw.target.clip(lower=1)
    oof, _ = walk(raw, first=2018, last=2026)
    z = prepare(raw)
    z["AM"] = z.am.clip(lower=1)
    z[BASES[1:]] = oof[BASES[1:]]
    z["log_ratio"] = np.log(z.Risk / z.q90)
    out, folds = [], []
    for year in range(2020, 2027):
        train = z[z.date.dt.year < year].dropna(subset=DIRECT)
        history = z[z.date.dt.year.between(year - 2, year - 1)].copy()
        test = z[z.date.dt.year == year].copy()
        if (
            train.date.max() >= test.date.min()
            or history.date.max() >= test.date.min()
            or test[DIRECT + BASES].isna().any().any()
        ):
            raise ValueError("Ineligible forward fold")
        for name in BASES:
            test[name + "_flag"] = rank_slots(test, test[name] / test.q90)
        inputs = ["log_ratio"]
        mapping = model().fit(history[inputs], history.event)
        if mapping[-1].coef_[0, 0] <= 0:
            raise ValueError("Risk probability map must preserve ranks")
        test["Risk"] = mapping.predict_proba(test[inputs])[:, 1]
        test["Core"] = fit(train, SMALL).predict_proba(test[SMALL])[:, 1]
        test["Core_flag"] = rank_slots(test, test.Core)
        monitor = queue(fit(train), test)
        test["Direct"] = monitor.probability
        test["Direct_flag"] = monitor.alert
        test["regime"] = pd.cut(
            test.market_shock,
            [-np.inf, 0.75, 1.5, np.inf],
            labels=["quiet", "normal", "stress"],
        )
        if not test.groupby("date").Direct_flag.sum().eq(QUOTA).all():
            raise ValueError("Insufficient alert candidates")
        out.append(test)
        folds.append(
            {
                "year": year,
                "train": len(train),
                "last_train": train.date.max(),
                "calibration": len(history),
                "first_test": test.date.min(),
                "last_test": test.date.max(),
                "test": len(test),
            }
        )
    return pd.concat(out), pd.DataFrame(folds)


def measures(df):
    rows = []
    max_hits = df.groupby("date").event.sum().clip(upper=QUOTA).sum()
    for name in MODELS:
        flags = df[name + "_flag"]
        hits = df.event[flags].sum()
        events = df.event.sum()
        rows.append(
            {
                "model": name,
                "days": df.date.nunique(),
                "n": len(df),
                "events": int(events),
                "capacity": int(max_hits),
                "alerts": flags.sum(),
                "hits": int(hits),
                "misses": int(events - hits),
                "precision": hits / flags.sum() if flags.any() else np.nan,
                "recall": hits / events if events else np.nan,
                "capacity_recall": hits / max_hits if max_hits else np.nan,
            }
        )
    return pd.DataFrame(rows)


def probabilities(df):
    rows = []
    for name in PROB:
        p = df[name]
        counts = (p - df.event).groupby(df.date).sum()
        rows.append(
            {
                "model": name,
                "mean_p": p.mean(),
                "rate": df.event.mean(),
                "brier": np.mean((p - df.event) ** 2),
                "day_count_mae": counts.abs().mean(),
                "day_count_rmse": np.sqrt((counts**2).mean()),
            }
        )
    return pd.DataFrame(rows)


def paired(df):
    rows = []
    dates = df.date.nunique()
    starts = np.random.default_rng(120).integers(dates, size=(3000, (dates + 19) // 20))
    idx = ((starts[:, :, None] + np.arange(20)) % dates).reshape(len(starts), -1)[
        :, :dates
    ]
    for metric, refs in [("precision", MODELS[:-1]), ("brier", PROB[:-1])]:
        for name in refs:
            if metric == "precision":
                delta = df.event * (
                    df.Direct_flag.astype(int) - df[name + "_flag"].astype(int)
                )
                den = df.Direct_flag
            else:
                delta = (df.Direct - df.event) ** 2 - (df[name] - df.event) ** 2
                den = pd.Series(1, index=df.index)
            d = delta.groupby(df.date).sum().to_numpy()
            n = den.groupby(df.date).sum().to_numpy()
            lo, hi = np.quantile(d[idx].sum(1) / n[idx].sum(1), [0.025, 0.975])
            rows.append(
                {
                    "metric": metric,
                    "baseline": name,
                    "delta": d.sum() / n.sum(),
                    "lo": lo,
                    "hi": hi,
                }
            )
    return pd.DataFrame(rows)


def calibration(df):
    rows = []
    for name in PROB:
        edges = [0, 0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 1.0000001]
        bands = pd.cut(df[name], edges, right=False, labels=False)
        for i, g in df.groupby(bands):
            rows.append(
                {
                    "model": name,
                    "lower": edges[i],
                    "upper": min(edges[i + 1], 1),
                    "n": len(g),
                    "mean_p": g[name].mean(),
                    "rate": g.event.mean(),
                }
            )
    return pd.DataFrame(rows)


def save(x, folds, out):
    out.mkdir(exist_ok=True, parents=True)
    groups = {
        "full": x,
        "2020-2025": x[x.date.dt.year < 2026],
        "2026": x[x.date.dt.year == 2026],
    }
    tables = {"folds": folds, "calibration": calibration(x)}
    for name, f in [
        ("summary", measures),
        ("paired", paired),
        ("probability", probabilities),
    ]:
        tables[name] = pd.concat([f(g).assign(window=w) for w, g in groups.items()])
    for label, k in [("year", x.date.dt.year), ("stock", x.code), ("regime", x.regime)]:
        tab = pd.concat(
            [measures(g).assign(**{label: s}) for s, g in x.groupby(k, observed=True)]
        )
        if label == "stock":
            tab = tab.drop(columns=["capacity", "capacity_recall"])
        tables[label] = tab
        if label != "stock":
            tables[label + "_probability"] = pd.concat(
                [
                    probabilities(g).assign(**{label: s})
                    for s, g in x.groupby(k, observed=True)
                ]
            )
    for name, df in tables.items():
        df.to_csv(out / (name + ".csv"), index=False, float_format="%.9f")
    for label in ["summary", "probability", "paired"]:
        print(tables[label].to_string(index=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("results_v3"))
    args = p.parse_args()
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    with threadpool_limits(limits=2):
        panel = load(args.data, end="2026-08-01")
        x, folds = evaluate(panel)
        save(x, folds, args.out)
