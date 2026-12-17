"""Frozen V1 models, stock-disjoint replication, and additive day-level statistics."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from download import verify
from expand import UNIVERSE
from experiment import SEED, fit_net, predict
from quotes import load, read_stock, split

QUANTILES = [0.50, 0.75, 0.90, 0.95, 0.99]
LABELS = ["00-50", "50-75", "75-90", "90-95", "95-99", "99-100"]
L1 = list(range(7)) + [13]
START = pd.Timestamp("2023-07-01", tz="Asia/Shanghai")


def standardize(x, mu, sd):
    x -= mu
    x /= sd
    np.clip(x, -8, 8, out=x)


def probabilities(models, x, d):
    net, tree, imb, prior = models
    z = x[d.i]
    return {
        "BookNet": predict(net, torch.from_numpy(x), d),
        "Tree-L1": tree.predict_proba(z[:, L1]),
        "Imbalance": imb.predict_proba(z[:, :1]),
        "Prior": np.broadcast_to(prior, (len(d), 3)),
    }


def fit(data):
    x, eligible = load(data)
    train, validation, _, _ = split(eligible, SEED)
    moments = x[train.i].astype("float64")
    mu = moments.mean(0)
    sd = np.maximum(moments.std(0), 1e-6)
    standardize(x, mu, sd)
    net, _ = fit_net(torch.from_numpy(x), train, validation, "BookNet")
    tree = HistGradientBoostingClassifier(
        max_iter=80, max_leaf_nodes=15, early_stopping=False, random_state=SEED
    ).fit(x[train.i][:, L1], train.y)
    imb = LogisticRegression(max_iter=300).fit(x[train.i][:, :1], train.y)
    prior = np.bincount(train.y) / len(train)
    models = net, tree, imb, prior
    thresholds = {
        k: np.quantile(np.abs(p[:, 2] - p[:, 0]), QUANTILES)
        for k, p in probabilities(models, x, validation).items()
        if k != "Prior"
    }
    return models, mu, sd, thresholds


def period(data, entry):
    """Push the cutoff into Parquet, then reuse V1's window and feature code."""
    path = data / entry["path"]
    verify(path, entry["sha256"])
    tab = pq.read_table(path, filters=[("available_at", ">=", START)])
    if not len(tab):
        return None, None
    # In-memory roundtrip keeps V1's reader unchanged and preserves decimal prices.
    buf = pa.BufferOutputStream()
    pq.write_table(tab, buf, compression=None)
    x, d = read_stock(pa.BufferReader(buf.getvalue()), entry["symbol"])
    if not len(d):
        return None, None
    i = d.i.to_numpy()
    delayed = d.delayed.notna().to_numpy()
    # The delayed entry is t+1 and exit t+2. Recover exact half-cent midpoints.
    j = i[delayed] + 1
    denom = np.round(2 * np.expm1(x[j, 6].astype("float64"))) / 2
    cross = np.zeros(len(d))
    cross[delayed] = 5000 * (x[j, 1] + x[j + 1, 1]) / denom
    d["later_cross"] = cross
    return x, d


def totals(d, p, cuts=None):
    """All rates are ratios of sums. No averaging per-name ratios."""
    y = d.y.to_numpy()
    pred = p.argmax(1)
    score = p[:, 2] - p[:, 0]
    side = np.sign(score) if cuts is not None else np.zeros(len(d))
    moving = (y != 1) & (side != 0)
    hit = (y - 1 == side) & (side != 0)
    confidence = np.abs(score)
    group = (
        np.searchsorted(cuts, confidence, side="right")
        if cuts is not None
        else np.zeros(len(d), dtype=int)
    )
    take = (group >= 3) & (side != 0)
    paired = take & d.delayed.notna().to_numpy()
    move = side * d.move.to_numpy()
    delayed = side * d.delayed.fillna(0).to_numpy()
    cross = d.cross.to_numpy()
    p = p.astype(float)
    p /= p.sum(1, keepdims=True)
    loss = -np.log(np.maximum(p[np.arange(len(d)), y], 1e-15))
    frame = {
        "n": np.ones(len(d), dtype=int),
        "loss": loss,
        "moving_n": moving,
        "hits": hit,
        "signals": take,
        "signal_hits": take & hit,
        "signal_moving": take & moving,
        "gross": move * take,
        "cross": cross * take,
        "net": (move - cross) * take,
        "pairs": paired,
        "paired": move * paired,
        "later": delayed * paired,
        "later_net": (delayed - d.later_cross.to_numpy()) * paired,
        "stale": d.stale_target.to_numpy(),
    }
    for a in range(3):
        for b in range(3):
            frame[f"c{a}{b}"] = (y == a) & (pred == b)
    counts = pd.DataFrame(frame)
    days = counts.groupby(d.day.to_numpy()).sum().rename_axis("day").reset_index()
    # For bins, include every nonzero directional score, even below q90.
    bins = None
    if cuts is not None:
        raw = pd.DataFrame(
            {
                "n": frame["n"],
                "hits": hit,
                "moving": moving,
                "ties": side == 0,
                "flat": y == 1,
                "gross": move,
                "net": move - cross,
                "score": confidence,
                "pairs": d.delayed.notna().to_numpy(),
                "later": delayed,
            }
        )
        bins = raw.groupby(group).sum().rename_axis("bin").reset_index()
    return days, bins


def process(data, cache, entry, fit_result, wait):
    models, mu, sd, cuts = fit_result
    symbol = entry["symbol"]
    out = cache / f"{symbol}.csv"
    if out.exists():
        return
    start = time.monotonic()
    while not (data / entry["path"]).exists():
        if time.monotonic() - start > wait:
            raise FileNotFoundError(entry["path"])
        time.sleep(5)
    x, d = period(data, entry)
    if d is None:
        out.write_text("day,model,n\n", encoding="utf8")
        print(symbol, 0, flush=True)
        return
    standardize(x, mu, sd)
    rows, buckets = [], []
    for name, p in probabilities(models, x, d).items():
        daily, bins = totals(d, p, cuts.get(name))
        rows.append(daily.assign(model=name))
        if bins is not None:
            buckets.append(bins.assign(model=name))
    pd.concat(buckets).to_csv(cache / f"{symbol}.bins.csv", index=False)
    temp = out.with_suffix(".tmp")
    pd.concat(rows).to_csv(temp, index=False)
    temp.replace(out)
    print(symbol, len(d), time.strftime("%H:%M:%S"), flush=True)


def run(data, cache, wait, count):
    cache.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    trained = fit(data)
    thresholds = pd.DataFrame(trained[-1], index=QUANTILES)
    check = cache / "thresholds.csv"
    if check.exists():
        old = pd.read_csv(check, index_col=0)
        np.testing.assert_allclose(old, thresholds, rtol=1e-6)
    thresholds.to_csv(check, index_label="quantile")
    for entry in UNIVERSE[6:count]:
        process(data, cache, entry, trained, wait)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, default=Path("data/v2_stats"))
    parser.add_argument(
        "--wait", type=int, default=0, help="max seconds to await each incoming file"
    )
    parser.add_argument("--count", type=int, choices=[53, 289], default=289)
    args = parser.parse_args()
    with threadpool_limits(limits=3):
        run(args.data, args.cache, args.wait, args.count)
