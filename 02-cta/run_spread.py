"""Replicate the exploratory spread tests without changing the V2 headline."""
import argparse
from pathlib import Path

import pandas as pd

from data_v2 import ALL
from engine import prepare, simulate
from run_v2 import WINDOWS, summarize
from shfe_data import check
from spread import choose_pairs, simulate_spreads


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--results", type=Path, default=Path("results_v2"))
    args = p.parse_args()
    args.results.mkdir(exist_ok=True, parents=True)
    data = pd.read_csv(args.cache / "expanded.csv.gz", parse_dates=["date"])
    check(data, ALL)
    m = prepare(data, ALL)
    pairs = choose_pairs(m)
    constant = simulate(m, kind="long", finish="2026-11-30", audit=True)
    scenarios = {key: {"model": key} for key in pairs.scores}
    scenarios.update({"fee_0": {"fee_bp": 0}, "fee_4": {"fee_bp": 4}, "fee_8": {"fee_bp": 8},
                      "lag_2": {"lag": 2}, "gap_2pct": {"limit": .02}})
    stats, monthly = [], {}
    for key, options in scenarios.items():
        print(key, flush=True)
        x = simulate_spreads(m, pairs, **options)
        monthly[key] = (1 + x.net).resample("ME").prod() - 1
        for window, (a, b) in WINDOWS.items():
            stats.append(dict(strategy=key, window=window, **summarize(x.loc[a:b], constant)))
    table = pd.DataFrame(stats)
    table.to_csv(args.results / "spread_metrics.csv", index=False, float_format="%.9f")
    pd.DataFrame(monthly).to_csv(args.results / "spread_monthly.csv", float_format="%.9f")
    print(table.loc[table.window.eq("forward")].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
