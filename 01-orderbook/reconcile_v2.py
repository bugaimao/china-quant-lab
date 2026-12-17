"""Independent reconciliation of H2 labels using timestamps and best quotes alone."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from download import verify
from expand import UNIVERSE

COLUMNS = [
    "available_at",
    "source_event_time",
    "bid_price_1",
    "ask_price_1",
    "bid_volume_1",
    "ask_volume_1",
    "stale",
    "missing_depth",
]


def inspect(path):
    table = pq.read_table(
        path,
        columns=COLUMNS,
        filters=[
            ("available_at", ">=", pd.Timestamp("2023-07-01", tz="Asia/Shanghai"))
        ],
    )
    clock = pd.DatetimeIndex(table["available_at"].to_pandas())
    event = pd.DatetimeIndex(table["source_event_time"].to_pandas())
    b = table["bid_price_1"].cast("double").to_numpy()
    a = table["ask_price_1"].cast("double").to_numpy()
    bid = np.rint(100 * b)
    ask = np.rint(100 * a)
    regular = np.zeros(len(clock), dtype=bool)
    regular[clock.indexer_between_time("09:30", "11:30", include_start=False)] = True
    regular[
        clock.indexer_between_time(
            "13:00", "14:57", include_start=False, include_end=False
        )
    ] = True
    quoted = (
        regular
        & (bid > 0)
        & (ask > bid)
        & (table["bid_volume_1"].to_numpy() > 0)
        & (table["ask_volume_1"].to_numpy() > 0)
        & ~table["missing_depth"].to_numpy()
    )
    good = (
        quoted
        & ~table["stale"].to_numpy()
        & ((clock - event) <= pd.Timedelta(seconds=15))
    )
    t = clock.to_series()
    past = pd.Series(good, index=clock).rolling("150s").sum().eq(10)
    proposal = past & t.shift(-1).sub(t).eq(pd.Timedelta(seconds=15))
    ok = proposal & pd.Series(quoted, index=clock).shift(-1, fill_value=False)
    midpoint = pd.Series(bid + ask, index=clock)
    step = midpoint.shift(-1) - midpoint
    return {
        "regular": regular.sum(),
        "past": past.sum(),
        "candidate": proposal.sum(),
        "down": (ok & (step < 0)).sum(),
        "flat": (ok & (step == 0)).sum(),
        "up": (ok & (step > 0)).sum(),
        "n": ok.sum(),
    }


def check(data, cache, count, out, wait=0):
    records = []
    out.mkdir(exist_ok=True, parents=True)
    for idx, item in enumerate(UNIVERSE[6:count], 6):
        path = data / item["path"]
        symbol = item["symbol"]
        stats = cache / f"{symbol}.csv"
        start = time.monotonic()
        while not stats.exists() and time.monotonic() - start < wait:
            time.sleep(3)
        verify(path, item["sha256"])
        fresh = inspect(path)
        frame = pd.read_csv(stats)
        if frame.empty:
            if fresh["n"] != 0:
                raise ValueError(symbol)
        else:
            sums = frame.groupby("model").sum(numeric_only=True)
            for i, name in enumerate(["down", "flat", "up"]):
                if not (
                    sums[[f"c{i}{j}" for j in range(3)]].sum(axis=1) == fresh[name]
                ).all():
                    raise ValueError(f"Reconciliation failed for {symbol} {name}")
        sample = "systematic" if idx < 53 else "replication"
        records.append({"sample": sample, "symbol": symbol, **fresh})
        if idx % 25 == 0:
            print("verified through", idx, symbol, flush=True)
    table = pd.DataFrame(records)
    table.to_csv(out / "label_audit.csv", index=False)
    print(table.groupby("sample").sum(numeric_only=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, default=Path("data/v2_stats"))
    parser.add_argument("--count", type=int, choices=[53, 289], default=289)
    parser.add_argument("--out", type=Path, default=Path("results_v2"))
    parser.add_argument("--wait", type=int, default=0)
    args = parser.parse_args()
    check(args.data, args.cache, args.count, args.out, args.wait)
