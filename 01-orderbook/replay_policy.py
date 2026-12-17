"""Test both sides of held-out historical quotes through the order JSON interface."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from execution_policy import FEATURES, decide, load_model, score
from hurdle import UNIVERSE, augment


def snapshot(raw):
    def side(prefix):
        return [
            [int(raw[f"{prefix}_price_{k}"] * 100), raw[f"{prefix}_volume_{k}"]]
            for k in range(1, 11)
            if raw[f"{prefix}_price_{k}"] is not None
        ]

    return {
        "symbol": raw["symbol"],
        "at": raw["available_at"].isoformat(),
        "event": raw["source_event_time"].isoformat(),
        "stale": raw["stale"],
        "bid": side("bid"),
        "ask": side("ask"),
    }


def verify(args):
    model = load_model(args.model, args.sha256)
    stats = []
    for e in UNIVERSE[53:]:
        z = pd.read_parquet(args.cache / (e["symbol"] + ".parquet"))
        eligible = z.loc[(z.day >= 20230701) & (z.side == 1)]
        if not len(eligible):
            continue
        sample = eligible.iloc[
            np.linspace(0, len(eligible) - 1, min(24, len(eligible)), dtype=int)
        ]
        half = len(z) // 2
        subset = augment(z.loc[np.r_[sample.index, sample.index + half]])
        # The cached table stacks the independent buy and sell counterfactuals.
        a = pd.DatetimeIndex(
            pd.to_datetime(sample.day.astype(str), format="%Y%m%d")
        ).tz_localize("Asia/Shanghai")
        a = a + pd.to_timedelta(sample.minute, unit="m").to_numpy()
        table = pq.read_table(args.data / e["path"], use_threads=False)
        idx = pd.DatetimeIndex(table["available_at"].to_pandas()).get_indexer(a)
        if (idx <= 0).any():
            raise ValueError(e["symbol"])
        raw = table.take(np.column_stack((idx - 1, idx)).ravel()).to_pylist()
        for i, row in enumerate(subset.itertuples()):
            k = i % len(a)
            req = {
                "parent_id": "test",
                "symbol": row.symbol,
                "side": "BUY" if row.side == 1 else "SELL",
                "shares": 500,
                "sellable": 500,
                "risk_approved": True,
                "session_open": True,
                "previous": snapshot(raw[k * 2]),
                "current": snapshot(raw[k * 2 + 1]),
            }
            actual = decide(model, json.loads(json.dumps(req)), a[k].to_pydatetime())
            ref = score(model, [getattr(row, name) for name in FEATURES])
            stats.append(
                (
                    row.symbol,
                    row.side,
                    abs(actual["predicted_saving_bp"] - ref),
                    actual["delay_seconds"] == 60,
                    (actual["delay_seconds"] == 60) != (ref > 1),
                )
            )
    df = pd.DataFrame(stats, columns=["symbol", "side", "error", "wait", "changed"])
    out = df.groupby("side").agg(
        stocks=("symbol", "nunique"),
        orders=("symbol", "size"),
        deferred=("wait", "sum"),
        decision_errors=("changed", "sum"),
        max_score_diff=("error", "max"),
    )
    print(out)
    if df.changed.any() or df.error.max() > 1e-9:
        raise ValueError("Score parity failed")
    out.to_csv(args.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--cache", type=Path, default=Path("data/execution"))
    p.add_argument(
        "--out", type=Path, default=Path("execution_results/online_check.csv")
    )
    p.add_argument("--model", type=Path, default=Path("data/sz500.json"))
    p.add_argument("--sha256", required=True)
    verify(p.parse_args())
