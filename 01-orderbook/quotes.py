"""Convert published quote grids into point-in-time predictors and markouts."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from download import FILES, verify

WINDOW = 9
FEATURES = [
    "imb1",
    "spread_ticks",
    "log_depth1",
    "mid_step",
    "ofi",
    "age_s",
    "log_mid",
    "imb3",
    "imb5",
    "imb10",
    "log_depth10",
    "gap_skew",
    "front_share",
    "imb_change",
]


def features(bids, asks, bvol, avol, age):
    """One feature row uses t and t-1. Boundary rows are masked by sample_index."""
    bid, ask = bids[:, 0], asks[:, 0]
    bv, av = bvol[:, 0], avol[:, 0]
    mid = (bid + ask) / 2
    spread = ask - bid
    size = bv + av
    prev = lambda a: np.roll(a, 1)
    flow = (
        bv * (bid >= prev(bid))
        - prev(bv) * (bid <= prev(bid))
        - av * (ask <= prev(ask))
        + prev(av) * (ask >= prev(ask))
    )

    def imb(k):
        b, a = bvol[:, :k].sum(1), avol[:, :k].sum(1)
        return (b - a) / np.maximum(b + a, 1)

    # Empty back levels have zero volume. Measure price gaps out to last visible level.
    total = bvol.sum(1) + avol.sum(1)
    far_bid = np.where(bids > 0, bids, np.inf).min(1)
    far_ask = asks.max(1)
    gap = (far_ask - ask) - (bid - far_bid)
    values = [
        imb(1),
        spread,
        np.log1p(size),
        mid - prev(mid),
        flow / np.maximum(size + prev(size), 1),
        age,
        np.log1p(mid),
        imb(3),
        imb(5),
        imb(10),
        np.log1p(total),
        gap,
        size / np.maximum(total, 1),
        imb(1) - prev(imb(1)),
    ]
    x = np.column_stack(values).astype("float32")
    x[~np.isfinite(x)] = 0
    return x, mid, spread


def sample_index(seconds, current_ok, quoted):
    # Ten consecutive raw snapshots supply nine consecutive two-row feature vectors.
    n = len(seconds)
    if n < WINDOW + 2:
        return np.array([], dtype=int)
    valid = np.lib.stride_tricks.sliding_window_view(current_ok, WINDOW + 1).all(1)
    i = np.where(valid)[0] + WINDOW
    i = i[i + 1 < n]
    return i[
        (seconds[i + 1] - seconds[i - WINDOW] == 15 * (WINDOW + 1)) & quoted[i + 1]
    ]


def read_stock(path: Path, symbol):
    table = pq.read_table(path)
    if set(table["symbol"].unique().to_pylist()) != {symbol}:
        raise ValueError("Wrong stock")
    available = pd.DatetimeIndex(table["available_at"].to_pandas()).tz_convert(
        "Asia/Shanghai"
    )
    event = pd.DatetimeIndex(table["source_event_time"].to_pandas()).tz_convert(
        "Asia/Shanghai"
    )
    seconds = available.as_unit("s").asi8
    age = (available - event).total_seconds().to_numpy()
    if (
        not available.is_monotonic_increasing
        or available.has_duplicates
        or not np.isfinite(age).all()
        or np.any(age < 0)
        or np.any(seconds % 15)
    ):
        raise ValueError("Invalid availability times")
    clock = (seconds + 8 * 3600) % 86400
    # Exclude opening boundary, closing auction and lunch.
    session = ((clock > 34200) & (clock <= 41400)) | ((clock > 46800) & (clock < 53820))

    def matrix(key):
        vals = np.stack(
            [
                table[f"{key}_{level}"].cast("double").to_numpy()
                for level in range(1, 11)
            ],
            1,
        )
        vals = np.nan_to_num(vals, copy=False)
        return np.rint(100 * vals) if "price" in key else vals

    bid, ask = matrix("bid_price"), matrix("ask_price")
    bv, av = matrix("bid_volume"), matrix("ask_volume")
    x, mid, spread = features(bid, ask, bv, av, age)
    quoted = (
        session
        & ~table["missing_depth"].to_numpy()
        & (spread > 0)
        & (bid[:, 0] > 0)
        & (bv[:, 0] > 0)
        & (av[:, 0] > 0)
    )
    current_ok = quoted & ~table["stale"].to_numpy() & (age <= 15)
    i = sample_index(seconds, current_ok, quoted)
    j = np.minimum(i + 2, len(mid) - 1)
    delayed = (seconds[j] - seconds[i] == 30) & quoted[j]
    data = pd.DataFrame(
        {
            "symbol": symbol,
            "day": available[i].tz_localize(None).normalize(),
            "i": i,
            "y": 1 + np.sign(mid[i + 1] - mid[i]).astype(int),
            "stale_target": ~current_ok[i + 1],
            "move": 1e4 * (mid[i + 1] - mid[i]) / mid[i],
            "cross": 1e4 * (spread[i] + spread[i + 1]) / (2 * mid[i]),
            "delayed": np.where(
                delayed, 1e4 * (mid[j] - mid[i + 1]) / mid[i + 1], np.nan
            ),
        }
    )
    return x, data


def load(folder):
    features_by_stock, observations = [], []
    offset = 0
    for entry in FILES:
        path = folder / entry["path"]
        verify(path, entry["sha256"])
        x, data = read_stock(path, entry["symbol"])
        data["i"] += offset
        features_by_stock.append(x)
        observations.append(data)
        offset += len(x)
        print("eligible", entry["symbol"], len(data), flush=True)
    return np.concatenate(features_by_stock), pd.concat(observations, ignore_index=True)


def split(df, seed):
    seen = df.symbol != FILES[-1]["symbol"]
    train = df[seen & (df.day < "2023-01-01")]
    validation = df[seen & (df.day >= "2023-01-01") & (df.day < "2023-07-01")]
    test = df[df.day >= "2023-07-01"]
    return (
        train.sample(n=min(240_000, len(train)), random_state=seed),
        validation,
        test[seen.loc[test.index]],
        test[~seen.loc[test.index]],
    )
