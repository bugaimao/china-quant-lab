"""Match the time path of exclusions but change which commodity receives each rank."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data_v2 import ALL
from engine import prepare, simulate
from learn import screened_target
from run_v2 import MASKS, WINDOWS, signal
from shfe_data import check


def mappings(n=199):
    # One mapping per replay keeps the persistence of each score and the ranking intact.
    original = np.arange(len(ALL))
    yield "actual", original
    rng = np.random.default_rng(2701)
    for family in ("all", "sector"):
        known = {tuple(original)}
        if family == "sector":
            from math import factorial, prod

            if prod(factorial(int(mask.sum())) for mask in MASKS.values()) <= n:
                raise ValueError("Too many within-group mappings")
        while len(known) <= n:
            order = original.copy()
            if family == "all":
                rng.shuffle(order)
            else:
                for mask in MASKS.values():
                    order[mask] = rng.permutation(original[mask])
            if tuple(order) not in known:
                known.add(tuple(order))
                yield family, order


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--results", type=Path, default=Path("results_v2"))
    args = p.parse_args()
    panel = pd.read_csv(args.cache / "expanded.csv.gz", parse_dates=["date"])
    check(panel, ALL)
    m = prepare(panel, ALL)
    scores = signal(m.slope)
    keep = np.ones(len(ALL), dtype=bool)
    out = []
    for j, (family, order) in enumerate(mappings()):

        def weights(t, history, order=order):
            return screened_target(scores[t, order], history, keep)

        x = simulate(m, weights_at=weights, finish="2026-11-30")
        for w in ["forward", "extension", "combined"]:
            a, b = WINDOWS[w]
            r = x.loc[a:b]
            years = len(r.resample("ME")) / 12
            growth = (1 + r.net).prod()
            out.append(
                [
                    j,
                    family,
                    w,
                    growth - 1,
                    growth ** (1 / years) - 1,
                    r.turnover.sum() / years,
                ]
            )
        if j % 25 == 0:
            print(j, flush=True)
    runs = pd.DataFrame(
        out,
        columns=["run", "family", "window", "cumulative", "cagr", "annual_turnover"],
    )
    checks = pd.read_csv(args.results / "screen_checks.csv")
    for row in checks[checks.case.eq("full")].itertuples():
        if row.window in runs.window.unique():
            got = runs.loc[
                runs.window.eq(row.window) & runs.family.eq("actual"), "cumulative"
            ].iloc[0]
            np.testing.assert_allclose(got, row.screen_return, atol=1e-8)
    runs.to_csv(args.results / "placebo.csv", index=False, float_format="%.9f")
    print(runs.groupby(["family", "window"]).cagr.describe())


if __name__ == "__main__":
    main()
