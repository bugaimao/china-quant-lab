"""Compare vector fills to a direct, independent Decimal walk of raw order books."""

import argparse
from decimal import Decimal as D
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from expand import UNIVERSE


def reference(book, arrival, side, grid, divisor):
    initial = book[arrival]
    mid = (initial["ask_price_1"] + initial["bid_price_1"]) / 2
    name = "ask" if side == 1 else "bid"
    for k in range(grid, 9):
        row = book.get(arrival + pd.Timedelta(seconds=15 * k))
        if (
            not row
            or row["stale"]
            or row["missing_depth"]
            or row["ask_price_1"] <= row["bid_price_1"]
        ):
            continue
        remaining = 500
        amount = D(0)
        for level in range(1, 11):
            take = min(remaining, (row[f"{name}_volume_{level}"] or 0) // divisor)
            if take:
                amount += take * row[f"{name}_price_{level}"]
            remaining -= take
        if not remaining:
            fee = max(D(5), amount / D(4000))
            tax_bp = (
                0
                if side == 1
                else (5 if arrival.strftime("%Y%m%d") >= "20230828" else 10)
            )
            tax_bp += D(".1") if arrival.strftime("%Y%m%d") >= "20220429" else D(".2")
            return float(
                10000 * ((amount - 500 * mid) * side + fee) / (500 * mid)
                + tax_bp * amount / (500 * mid)
            )
    return np.nan


def check(folder, cache, out):
    results = []
    for e in UNIVERSE[::7]:
        f = pq.ParquetFile(folder / e["path"])
        x = pd.read_parquet(cache / (e["symbol"] + ".parquet"))
        for g in sorted({0, f.num_row_groups // 2, f.num_row_groups - 1}):
            block = f.read_row_group(g)
            t = pd.DatetimeIndex(block["available_at"].to_pandas()).tz_convert(
                "Asia/Shanghai"
            )
            y = x[
                x.day.between(
                    int(t[0].strftime("%Y%m%d")), int(t[-1].strftime("%Y%m%d"))
                )
            ].copy()
            arrivals = (
                pd.DatetimeIndex(
                    pd.to_datetime(y.day.astype(str), format="%Y%m%d")
                ).tz_localize("Asia/Shanghai")
                + pd.to_timedelta(y.minute, unit="m").to_numpy()
            )
            mask = (arrivals >= t[0]) & (arrivals + pd.Timedelta(minutes=2) <= t[-1])
            if not mask.any():
                continue
            times = arrivals[mask]
            ids = t.get_indexer(times.unique())
            if (ids < 0).any():
                raise ValueError("Missing anchor")
            ix = np.unique((ids[:, None] + np.arange(9)).ravel())
            ix = ix[ix < len(t)]
            book = dict(zip(t[ix], block.take(ix).to_pylist()))
            for col, k, divisor in [
                ("early", 1, 1),
                ("late", 4, 1),
                ("early25", 1, 4),
                ("late25", 4, 4),
            ]:
                actual = y.loc[mask, col].to_numpy()
                expected = np.array(
                    [
                        reference(book, ti, int(s), k, divisor)
                        for ti, s in zip(times, y.loc[mask, "side"])
                    ]
                )
                np.testing.assert_allclose(
                    actual, expected, rtol=0, atol=1e-7, equal_nan=True
                )
                results.append(
                    [
                        col,
                        len(actual),
                        np.isnan(actual).sum(),
                        np.max(
                            np.abs(actual - expected),
                            initial=0,
                            where=np.isfinite(actual),
                        ),
                    ]
                )
    df = pd.DataFrame(results, columns=["case", "orders", "missing", "max_diff_bp"])
    audit = df.groupby("case").agg(
        {"orders": "sum", "missing": "sum", "max_diff_bp": "max"}
    )
    audit.to_csv(out)
    print(audit)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--cache", type=Path, default=Path("data/execution"))
    p.add_argument(
        "--out", type=Path, default=Path("execution_results/reconciliation.csv")
    )
    a = p.parse_args()
    check(a.data, a.cache, a.out)
