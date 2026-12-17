"""Arrival-price shortfall for pre-existing orders, evaluated at executable quotes."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from download import verify
from expand import UNIVERSE

HERE = Path(__file__).parent
L1 = [
    "pressure",
    "step",
    "change",
    "spread",
    "depth",
    "opposite",
    "log_price",
    "minute",
]
FULL = L1 + ["pressure3", "pressure10", "sweep", "shape", "outer_change"]
TIMES = list(range(575, 686, 5)) + list(range(785, 891, 5))
SIZE = 500


def sweep(prices, volumes, size=SIZE, fraction=1.0):
    """Marketable quote VWAP; do not give partial fills fictitious residual prices."""
    shares = np.floor(volumes * fraction)
    before = shares.cumsum(-1) - shares
    take = np.minimum(shares, np.maximum(0, size - before))
    value = (prices * take).sum(-1) / size
    return np.where(take.sum(-1) == size, value, np.nan)


def first_price(prices, first):
    """Search only forward, from the indicated grid through the common deadline."""
    valid = np.isfinite(prices[:, first:])
    i = first + valid.argmax(axis=1)
    ok = valid.any(axis=1)
    return np.where(ok, prices[np.arange(len(prices)), i], np.nan), np.where(ok, i, -1)


def cost(mid, fill, side, day):
    value = SIZE * fill
    commission = np.maximum(5, 0.00025 * value)
    transfer_bp = np.where(day < 20220429, 0.2, 0.1)
    stamp_bp = np.where(day < 20230828, 10.0, 5.0) * (side == -1)
    fees = commission + (transfer_bp + stamp_bp) * value / 10000
    return (side * (fill - mid) + fees / SIZE) * 10000 / mid


def read_book(folder, entry):
    path = folder / entry["path"]
    verify(path, entry["sha256"])
    t = pq.read_table(path)
    if t["symbol"].unique().to_pylist() != [entry["symbol"]]:
        raise ValueError("Wrong security")
    at = pd.DatetimeIndex(t["available_at"].to_pandas()).tz_convert("Asia/Shanghai")
    source = pd.DatetimeIndex(t["source_event_time"].to_pandas())
    seconds = at.as_unit("s").asi8
    if (np.diff(seconds) <= 0).any() or np.any(seconds % 15) or (source > at).any():
        raise ValueError("Quote timestamp violation")
    clock = (seconds + 28800) % 86400
    ok = ~(t["missing_depth"].to_numpy() | t["stale"].to_numpy())
    ok &= (at - source).total_seconds().to_numpy() <= 15
    ok &= (
        t["ask_price_1"].cast("double").to_numpy()
        > t["bid_price_1"].cast("double").to_numpy()
    )
    i = np.flatnonzero(np.isin(clock, np.array(TIMES) * 60))
    anchors = len(i)
    i = i[i > 0]
    i = i[ok[i] & ok[i - 1] & (seconds[i] - seconds[i - 1] == 15)]
    if not len(i):
        raise ValueError("No usable dates for " + entry["symbol"])
    times = seconds[i, None] + np.arange(-1, 9) * 15
    loc = np.minimum(np.searchsorted(seconds, times), len(seconds) - 1)
    active = (seconds[loc] == times) & ok[loc]
    t = t.take(pa.array(loc.ravel()))
    loc = np.arange(loc.size).reshape(loc.shape)

    # Keep all t and t-1 depth, reduce future rows to two VWAP vectors.
    def array(side, name):
        cols = [t[f"{side}_{name}_{k}"].cast("double").to_numpy() for k in range(1, 11)]
        return np.nan_to_num(np.stack(cols, 1), copy=False)

    book, fills = {}, {}
    for side in ("bid", "ask"):
        p, v = array(side, "price"), array(side, "volume")
        book[side] = p[loc[:, :2]], v[loc[:, :2]]
        fills[side] = {
            key: np.where(active[:, 1:], sweep(p, v, fraction=f)[loc[:, 1:]], np.nan)
            for key, f in (("base", 1.0), ("thin", 0.25))
        }
    bp, bv = book["bid"]
    ap, av = book["ask"]
    mid = (ap[:, :, 0] + bp[:, :, 0]) / 2
    day = at[i].strftime("%Y%m%d").astype(int).to_numpy()
    sides = []
    for side, key in [(1, "ask"), (-1, "bid")]:
        p, v = book[key]
        a = pd.DataFrame(
            {"day": day, "minute": clock[i] // 60, "side": side, "mid": mid[:, 1]}
        )
        a["spread"] = np.rint((ap[:, 1, 0] - bp[:, 1, 0]) * 100)
        a["log_price"] = np.log(a.mid)
        a["step"] = side * (mid[:, 1] / mid[:, 0] - 1) * 1e4
        a["depth"] = np.log1p(bv[:, 1, 0] + av[:, 1, 0])
        a["opposite"] = np.log1p(v[:, 1, 0])
        for k, name in [(1, "pressure"), (3, "pressure3"), (10, "pressure10")]:
            b, s = bv[:, :, :k].sum(-1), av[:, :, :k].sum(-1)
            ratio = side * (b - s) / (b + s)
            a[name] = ratio[:, 1]
            if k in (1, 10):
                a["change" if k == 1 else "outer_change"] = ratio[:, 1] - ratio[:, 0]
        a["sweep"] = side * (fills[key]["base"][:, 0] - p[:, 1, 0]) * 1e4 / a.mid
        a["shape"] = v[:, 1, 0] / v[:, 1].sum(-1)
        for name, first, mode in [
            ("early", 1, "base"),
            ("late", 4, "base"),
            ("early30", 2, "base"),
            ("late30", 5, "base"),
            ("early25", 1, "thin"),
            ("late25", 4, "thin"),
        ]:
            price, grid = first_price(fills[key][mode], first)
            a[name] = cost(a.mid, price, side, day)
            if name in ("early", "late"):
                a[name + "_grid"] = grid
        a["symbol"] = entry["symbol"]
        a["anchors"] = anchors
        sides.append(a)
    return pd.concat(sides, ignore_index=True)


def cached(folder, cache, entry):
    path = cache / (entry["symbol"] + ".parquet")
    if not path.exists():
        z = read_book(folder, entry)
        tmp = path.with_suffix(".tmp")
        z.to_parquet(tmp, index=False)
        tmp.replace(path)
        print(entry["symbol"], len(z), flush=True)
    return path


def learn(train):
    y = (train.early.fillna(100) - train.late.fillna(100)).clip(-50, 50)
    models = {}
    for key, cols in [("l1", L1), ("full", FULL)]:
        model = HistGradientBoostingRegressor(
            max_leaf_nodes=12,
            max_iter=100,
            min_samples_leaf=250,
            learning_rate=0.06,
            l2_regularization=5,
            early_stopping=False,
            random_state=17,
        )
        models[key] = model.fit(train[cols], y)
    return models


def run(folder, cache, out, count, prepare):
    pa.set_cpu_count(2)
    cache.mkdir(parents=True, exist_ok=True)
    paths = [cached(folder, cache, e) for e in UNIVERSE[:count]]
    if prepare:
        return
    from execution_eval import evaluate

    dev = pd.concat([pd.read_parquet(p) for p in paths[:6]], ignore_index=True)
    train = dev[dev.day < 20230101]
    models = learn(train)
    for name, batch in [
        ("diagnostic", paths[:6]),
        ("pilot", paths[6:53]),
        ("replication", paths[53:]),
    ]:
        if batch:
            evaluate(models, batch, out / name, name, L1, FULL)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--cache", type=Path, default=Path("data/execution"))
    p.add_argument("--out", type=Path, default=Path("execution_results"))
    p.add_argument(
        "--count", type=int, default=289, choices=range(6, 290), metavar="6..289"
    )
    p.add_argument("--prepare", action="store_true")
    args = p.parse_args()
    with threadpool_limits(limits=2):
        run(args.data, args.cache, args.out, args.count, args.prepare)
