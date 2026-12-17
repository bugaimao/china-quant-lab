"""Pool additive out-of-sample counts by stock, calendar month, day, and confidence."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from expand import UNIVERSE
from extend import LABELS, SEED

CELLS = [f"c{a}{b}" for a in range(3) for b in range(3)]


def ratio(a, b):
    return a / b.where(b > 0)


def summarize(table, keys):
    g = table.groupby(keys).sum(numeric_only=True)
    p = g[CELLS].to_numpy().reshape(-1, 3, 3)
    actual = p.sum(2)
    predicted = p.sum(1)
    tp = p.diagonal(axis1=1, axis2=2)
    n = g.n
    if not np.array_equal(n, actual.sum(1)):
        raise ValueError("Confusion matrix does not sum to sample size")
    with np.errstate(invalid="ignore"):
        balanced = (tp / actual).mean(1)
        f1 = (2 * tp / (actual + predicted)).mean(1)
    return pd.DataFrame(
        {
            "n": n,
            "loss": g.loss / n,
            "flat_accuracy": actual[:, 1] / n,
            "accuracy": tp.sum(1) / n,
            "balanced_accuracy": balanced,
            "macro_f1": f1,
            "moving_n": g.moving_n,
            "moving_hit": ratio(g.hits, g.moving_n),
            "signals": g.signals,
            "coverage": g.signals / n,
            "signal_hit": ratio(g.signal_hits, g.signals),
            "signal_moving_n": g.signal_moving,
            "signal_moving_hit": ratio(g.signal_hits, g.signal_moving),
            "gross_bp": ratio(g.gross, g.signals),
            "cross_bp": ratio(g.cross, g.signals),
            "net_bp": ratio(g.net, g.signals),
            "pairs": g.pairs,
            "paired_bp": ratio(g.paired, g.pairs),
            "later_bp": ratio(g.later, g.pairs),
            "later_net_bp": ratio(g.later_net, g.pairs),
            "stale_n": g.stale,
        }
    ).reset_index()


def confidence(table):
    g = table.groupby(["sample", "model", "bin"]).sum(numeric_only=True)
    return (
        pd.DataFrame(
            {
                "n": g.n,
                "coverage": g.n / g.n.groupby(level=[0, 1]).transform("sum"),
                "mean_abs_score": g.score / g.n,
                "flat_share": g.flat / g.n,
                "ties": g.ties,
                "hit": g.hits / g.n,
                "moving_n": g.moving,
                "moving_hit": ratio(g.hits, g.moving),
                "gross_bp": g.gross / g.n,
                "net_bp": g.net / g.n,
                "later_bp": ratio(g.later, g.pairs),
            }
        )
        .reset_index()
        .replace({"bin": dict(enumerate(LABELS))})
    )


def intervals(table):
    rows = []
    for sample, t in table.groupby("sample"):
        d = t.groupby(["day", "model"]).sum(numeric_only=True).unstack("model")
        n = len(d)
        rng = np.random.default_rng(SEED)
        starts = rng.integers(n, size=(3000, (n + 4) // 5))
        idx = ((starts[:, :, None] + np.arange(5)) % n).reshape(len(starts), -1)[:, :n]

        def record(metric, numerator, denominator, idx=idx, sample=sample, n=n):
            num = numerator.to_numpy()
            den = denominator.to_numpy()
            est = num[idx].sum(1) / den[idx].sum(1)
            lo, hi = np.quantile(est, [0.025, 0.975])
            rows.append(
                {
                    "sample": sample,
                    "days": n,
                    "metric": metric,
                    "estimate": num.sum() / den.sum(),
                    "lo": lo,
                    "hi": hi,
                }
            )

        for other in ["Tree-L1", "Imbalance", "Prior"]:
            record(f"loss_vs_{other}", d.loss.BookNet - d.loss[other], d.n.BookNet)
        record("net_bp", d.net.BookNet, d.signals.BookNet)
        record("later_net_bp", d.later_net.BookNet, d.pairs.BookNet)
        record("moving_hit", d.hits.BookNet, d.moving_n.BookNet)
        record("signal_hit", d.signal_hits.BookNet, d.signals.BookNet)
        record(
            "accuracy_vs_flat",
            d.c00.BookNet + d.c22.BookNet - d.c10.BookNet - d.c12.BookNet,
            d.n.BookNet,
        )
    return pd.DataFrame(rows)


def collect(cache, count, out):
    out.mkdir(parents=True, exist_ok=True)
    frames, buckets, coverage = [], [], []
    for idx, entry in enumerate(UNIVERSE[6:count], 6):
        symbol = entry["symbol"]
        sample = "systematic" if idx < 53 else "replication"
        frame = pd.read_csv(cache / f"{symbol}.csv")
        coverage.append(
            {
                "sample": sample,
                "symbol": symbol,
                "first": entry["first_day"],
                "last": entry["last_day"],
                "raw_rows": entry["rows"],
                "test_days": frame.day.nunique(),
                "test_n": frame[frame.model == "BookNet"].n.sum(),
            }
        )
        if frame.empty:
            continue
        if (
            frame.day.min() < "2023-07-01"
            or frame.groupby("day").model.nunique().min() != 4
        ):
            raise ValueError(symbol)
        frames.append(
            frame.assign(sample=sample, symbol=symbol, month=frame.day.str[:7])
        )
        buckets.append(pd.read_csv(cache / f"{symbol}.bins.csv").assign(sample=sample))
    table = pd.concat(frames, ignore_index=True)
    keys = ["sample", "model"]
    counts = table.groupby(keys).sum(numeric_only=True)[CELLS]
    output = {
        "summary": summarize(table, keys),
        "stocks": summarize(table, keys + ["symbol"]),
        "month": summarize(table, keys + ["month"]),
        "bins": confidence(pd.concat(buckets)),
        "intervals": intervals(table),
        "coverage": pd.DataFrame(coverage),
        "confusion": counts.reset_index(),
        "thresholds": pd.read_csv(cache / "thresholds.csv"),
    }
    for name, df in output.items():
        df.to_csv(out / f"{name}.csv", index=False, float_format="%.9f")
    print(output["summary"].to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("data/v2_stats"))
    p.add_argument("--count", type=int, default=289, choices=[53, 289])
    p.add_argument("--out", type=Path, default=Path("results_v2"))
    args = p.parse_args()
    collect(args.cache, args.count, args.out)
