"""Independently reconcile forecast eligibility with Pandas time-index operations."""

import argparse
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from download import FILES, verify


def reconcile(folder, out):
    rows = []
    for k, f in enumerate(FILES):
        path = folder / f["path"]
        verify(path, f["sha256"])
        d = pq.read_table(
            path,
            columns=[
                "available_at",
                "source_event_time",
                "bid_price_1",
                "ask_price_1",
                "bid_volume_1",
                "ask_volume_1",
                "stale",
                "missing_depth",
            ],
        ).to_pandas()
        d = d.set_index("available_at").sort_index()
        session = d.index.indexer_between_time("09:30", "11:30", include_start=False)
        end = d.index.indexer_between_time(
            "13:00", "14:57", include_start=False, include_end=False
        )
        d = d.iloc[list(session) + list(end)].sort_index()
        b, a = d.bid_price_1.astype(float), d.ask_price_1.astype(float)
        quoted = (
            (a > b)
            & (b > 0)
            & ~d.missing_depth
            & (d.bid_volume_1 > 0)
            & (d.ask_volume_1 > 0)
        )
        fresh = (
            quoted
            & ~d.stale
            & ((d.index - d.source_event_time) <= pd.Timedelta(seconds=15))
        )
        past = fresh.rolling("150s").sum().eq(10)
        next_grid = d.index.to_series().diff().shift(-1).eq(pd.Timedelta(seconds=15))
        target = quoted.shift(-1, fill_value=False)
        possible = past & next_grid
        valid = possible & target
        mid2 = (100 * a).round() + (100 * b).round()
        flat = mid2.shift(-1).eq(mid2)
        for period, mask in [
            ("2022", d.index < "2023-01-01"),
            ("2023H1", (d.index >= "2023-01-01") & (d.index < "2023-07-01")),
            ("2023H2", d.index >= "2023-07-01"),
        ]:
            rows.append(
                {
                    "symbol": f["symbol"],
                    "unseen": k == len(FILES) - 1,
                    "period": period,
                    "regular_rows": mask.sum(),
                    "history_ok": (past & mask).sum(),
                    "next_grid": (possible & mask).sum(),
                    "eligible": (valid & mask).sum(),
                    "flat": (valid & mask & flat).sum(),
                }
            )
    audit = pd.DataFrame(rows)
    sample = pd.read_csv(out / "sample.csv").set_index("split")
    for name, subset in [
        ("eligible", audit),
        ("validation", audit[(audit.period == "2023H1") & ~audit.unseen]),
        ("test", audit[(audit.period == "2023H2") & ~audit.unseen]),
        ("transfer", audit[(audit.period == "2023H2") & audit.unseen]),
    ]:
        if (
            subset.eligible.sum() != sample.loc[name, "n"]
            or subset.flat.sum() != sample.loc[name, "flat"]
        ):
            raise ValueError(f"Failed to reconcile {name}")
    audit.to_csv(out / "coverage.csv", index=False)
    print("Window and flat-label counts reconciled.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=Path("data"), type=Path)
    parser.add_argument("--out", default=Path("results"), type=Path)
    args = parser.parse_args()
    reconcile(args.data, args.out)
