"""Recompute pilot/expansion signal counts with a separate wide Pandas clock grid."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


def clocks(path):
    levels = [f"{s}_volume_{k}" for s in ("bid", "ask") for k in range(1, 6)]
    fields = [
        "available_at",
        "source_event_time",
        "stale",
        "missing_depth",
        "bid_price_1",
        "ask_price_1",
        *levels,
    ]
    table = pq.read_table(path, columns=fields)
    for key in ["bid_price_1", "ask_price_1"]:
        table = table.set_column(
            table.schema.get_field_index(key), key, table[key].cast("float64")
        )
    df = (
        table.to_pandas().set_index("available_at").between_time("09:30:15", "09:45:00")
    )
    current = df.index.to_series() - df.source_event_time < pd.Timedelta(seconds=15)
    keep = current & ~df.stale & ~df.missing_depth & (df.ask_price_1 > df.bid_price_1)
    q = df.loc[keep].copy()
    bv = q[levels[:5]].sum(axis=1)
    av = q[levels[5:]].sum(axis=1)
    q["imb"] = (bv - av) / (bv + av)
    q["mid"] = (q.bid_price_1 + q.ask_price_1) / 2
    q["spread"] = (q.ask_price_1 - q.bid_price_1) / q.mid * 10000
    q["date"] = q.index.normalize()
    q["t"] = q.index.strftime("%H:%M:%S")
    times = pd.date_range("2022-01-03 09:30:15", periods=60, freq="15s").strftime(
        "%H:%M:%S"
    )
    mid = q.pivot(index="date", columns="t", values="mid").reindex(columns=times)
    imbalance = q.pivot(index="date", columns="t", values="imb").reindex(columns=times)
    spread = q.pivot(index="date", columns="t", values="spread").reindex(columns=times)
    ok = (
        (mid.count(axis=1) >= 45)
        & mid.iloc[:, 0].notna()
        & mid.iloc[:, -4:].notna().all(axis=1)
        & (mid.iloc[:, -1] <= 200)
    )
    return pd.DataFrame(
        {
            "shock": (mid.iloc[:, -1] / mid.iloc[:, 0] - 1) * 10000,
            "pull": (1 - mid.iloc[:, -1] / mid.max(axis=1)) * 10000,
            "imb": imbalance.iloc[:, -4:].mean(axis=1),
            "spread": spread.iloc[:, -1],
        }
    ).loc[ok]


def check(group, files, folder, reference):
    frames = []
    for f in files:
        path = folder / f["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != f["sha256"]:
            raise ValueError("Source mismatch")
        frames.append(clocks(path))
    check_counts(group, pd.concat(frames), reference)


def check_counts(group, x, reference):
    by_day = x.shock.groupby(level=0)
    relative = x.shock - by_day.transform("median")
    ok = by_day.transform("size") >= 4
    x["main"] = ok & (relative >= 100) & (x.spread <= 20) & (x.pull >= 15) & (x.imb < 0)
    x["continuation"] = ok & (relative >= 300) & (x.spread <= 20) & (x.imb > 0)
    periods = {
        "development": x.index.year == 2022,
        "validation": (x.index.year == 2023) & (x.index.month <= 6),
        "test": (x.index.year == 2023) & (x.index.month >= 7),
    }
    for period, mask in periods.items():
        for case in ["main", "continuation"]:
            row = reference.loc[(group, period, case)]
            if (
                int(ok[mask].sum()) != row.eligible
                or int(x.loc[mask, case].sum()) != row.signals
            ):
                raise ValueError(f"Count mismatch: {group}, {period}, {case}")
    print(group, "counts reconciled", len(x), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("../data"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    scores = pd.read_csv(args.out / "overlay.csv").set_index(
        ["group", "period", "case"]
    )
    universe = json.loads(
        (Path(__file__).resolve().parents[1] / "universe.json").read_text("utf8")
    )
    check("pilot", universe[:6], args.data, scores)
    check("expansion", universe[6:53], args.data, scores)
    if args.all:
        check("holdout", universe[53:], args.data, scores)
