"""Pair identical cost and fill-clock shocks on two independently financed books."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data_v2 import ALL
from engine import prepare
from guarded_pair import paired
from replay_orders import replay
from run_v2 import WINDOWS, signal
from shfe_data import check


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--results", type=Path, default=Path("results_v2"))
    a = p.parse_args()
    panel = pd.read_csv(a.cache / "expanded.csv.gz", parse_dates=["date"])
    check(panel, ALL)
    m = prepare(panel, ALL)
    scores = signal(m.slope)
    base = pd.read_csv(
        a.results / "guarded_daily.csv", parse_dates=["date"], index_col="date"
    )
    rows = []
    for delayed in [False, True]:
        for fee in [2, 5, 10]:
            books = []
            for name in ["screen", "long"]:
                book = replay(
                    m,
                    scores,
                    1,
                    True,
                    filter_low=name == "screen",
                    delayed_entry=delayed,
                    fee_bp=fee,
                )
                if not delayed and fee == 2:
                    assert book.index.equals(base.index)
                    np.testing.assert_allclose(book.ret, base[name], rtol=0, atol=1e-12)
                books.append(book)
            for period in ["forward", "extension", "combined"]:
                start, stop = WINDOWS[period]
                x, y = [book.loc[start:stop] for book in books]
                rows.append(
                    dict(
                        window=period,
                        clock="close" if delayed else "open",
                        fee_bp=fee,
                        screen_shifted=x.shifted.sum(),
                        long_shifted=y.shifted.sum(),
                        **paired(x, y, 20),
                    )
                )
            print(
                rows[-3]["clock"],
                fee,
                rows[-3]["screen_cagr"],
                rows[-3]["long_cagr"],
                flush=True,
            )
    pd.DataFrame(rows).to_csv(
        a.results / "entry_stress.csv", index=False, float_format="%.12g"
    )


if __name__ == "__main__":
    main()
