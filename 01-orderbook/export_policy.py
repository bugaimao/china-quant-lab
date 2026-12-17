"""Train the frozen waiting policy locally and export data-only regression trees."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from hurdle import COLUMNS, UNIVERSE, augment, fit


def export(model):
    if list(model.feature_names_in_) != COLUMNS:
        raise ValueError("Column order changed")
    trees = []
    for predictors in model._predictors:
        (tree,) = predictors
        nodes = []
        for n in tree.nodes:
            if n["is_categorical"]:
                raise ValueError("Unsupported split")
            if n["is_leaf"]:
                nodes.append([float(n["value"])])
            else:
                nodes.append(
                    [
                        int(n["feature_idx"]),
                        float(n["num_threshold"]),
                        int(n["left"]),
                        int(n["right"]),
                        bool(n["missing_go_to_left"]),
                    ]
                )
        trees.append(nodes)
    return {
        "version": "sz500-v1",
        "cutoff": "2023-06-30",
        "features": COLUMNS,
        "base": float(model._baseline_prediction.item()),
        "trees": trees,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("data/execution"))
    p.add_argument("--output", type=Path, default=Path("data/sz500.json"))
    p.add_argument("--audit", type=Path, default=Path("execution_results/parity.csv"))
    args = p.parse_args()
    from execution_policy import score

    paths = [args.cache / (e["symbol"] + ".parquet") for e in UNIVERSE]
    model = fit(paths[:53])
    payload = export(model)
    content = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode(
        "ascii"
    )
    result = json.loads(content)
    rows = []
    for path in paths[53:]:
        x = pd.read_parquet(path, columns=COLUMNS[:-2] + ["mid", "day"])
        z = augment(x[x.day >= 20230701].iloc[::41])
        if z.empty:
            continue
        expected = model.predict(z[COLUMNS])
        got = np.array(
            [score(result, a) for a in z[COLUMNS].itertuples(index=False, name=None)]
        )
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-10)
        assert np.array_equal(got > 1, expected > 1)
        rows.append(
            [len(z), int((got > 1).sum()), float(np.max(np.abs(got - expected)))]
        )
    if not rows:
        raise ValueError("No held-out replay")
    checks = pd.DataFrame(rows, columns=["n", "wait", "abs_error"])
    pd.DataFrame(
        [
            {
                "stocks": len(checks),
                "rows": checks.n.sum(),
                "wait": checks.wait.sum(),
                "max_abs_error": checks.abs_error.max(),
                "decision_errors": 0,
            }
        ]
    ).to_csv(args.audit, index=False)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_bytes(content)
    tmp.replace(args.output)
    print("sha256", hashlib.sha256(content).hexdigest())


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
