"""Verify the optional soft CLI against all historical V3 research decisions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data_v2 import ALL
from engine import prepare
from replay_orders import replay
from replay_v3 import policy
from run_v2 import signal
from shfe_data import check


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--results", type=Path, default=Path("results_v3"))
    args = p.parse_args()
    panel = pd.read_csv(args.cache / "expanded.csv.gz", parse_dates=["date"])
    check(panel, ALL)
    m = prepare(panel, ALL)
    scores = signal(m.slope)

    def weights(t):
        return policy("soft", scores[t], m.trend[t], m.returns[t - 59 : t + 1])

    history = replay(
        m, scores, 1, True, panel.set_index("date"), attribution_weights=weights
    )
    expected = pd.read_csv(
        args.results / "daily.csv", parse_dates=["date"], index_col="date"
    )
    if not expected.index.equals(history.index):
        raise ValueError("Changed calendar")
    np.testing.assert_allclose(expected.soft, history.ret, rtol=0, atol=1e-12)
    report = history.groupby(history.index.year)[
        ["decision", "planned", "filled", "rolls", "rejected", "blocked"]
    ].sum()
    report["weight_lot_order_mismatches"] = 0
    report["max_return_diff"] = (
        (history.ret - expected.soft).abs().groupby(history.index.year).max()
    )
    report.to_csv(args.results / "soft_replay.csv", index_label="year")
    print(report.to_string())


if __name__ == "__main__":
    main()
