"""After-the-fact attribution: shrink old waits uniformly within each bucket."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from clock_study import collapse, payoffs, policies
from execution_eval import interval


def conditional(z):
    q = z.copy()
    old = q.fast.to_numpy() > 1
    actions = policies(q.fast.to_numpy(), q.slow.to_numpy(), q.mid.to_numpy())
    net = (
        payoffs(q.early.to_numpy(), q.late.to_numpy())[1]
        + payoffs(q.early30.to_numpy(), q.late30.to_numpy())[1]
    ) / 2
    key = [q.symbol, q.day, q.side]
    counts = pd.Series(old, index=q.index).groupby(key).transform("sum").to_numpy()
    n = pd.Series(old, index=q.index).groupby(key).transform("size").to_numpy()
    records = []
    for label in ("average", "joint", "tick"):
        a = actions[label]
        target = pd.Series(a, index=q.index).groupby(key).transform("sum").to_numpy()
        # Preserve the old binary choice where possible. Thin, or top up from non-waits.
        prob = np.where(
            old,
            np.minimum(target / np.maximum(1, counts), 1),
            np.maximum(target - counts, 0) / np.maximum(1, n - counts),
        )
        np.testing.assert_allclose(
            pd.Series(prob - a, index=q.index).groupby(key).sum(), 0, atol=1e-9
        )
        delta = (a - prob) * net
        daily = collapse(q.day, {"n": np.ones(len(q)), "saved": delta})
        lo, hi = interval(daily)
        records.append(
            {
                "rule": label,
                "orders": len(z),
                "waits": int(a.sum()),
                "retained": int((a & old).sum()),
                "extra": int((a & ~old).sum()),
                "removed": int((old & ~a).sum()),
                "actual": (a * net).mean(),
                "matched": (prob * net).mean(),
                "timing": delta.mean(),
                "lo": lo,
                "hi": hi,
            }
        )
    return pd.DataFrame(records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/clocks/paired.parquet"))
    p.add_argument("--out", type=Path, default=Path("results_v3/controls.csv"))
    a = p.parse_args()
    result = conditional(pd.read_parquet(a.data))
    result.to_csv(a.out, index=False, float_format="%.13g")
    print(result.to_string(index=False))
