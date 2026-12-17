"""Train two response horizons using the same pre-trade features and stocks."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from execution_policy import score
from export_policy import export
from hurdle import COLUMNS, UNIVERSE, augment, fit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("data/execution"))
    p.add_argument("--out", type=Path, default=Path("data/clocks"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    paths = [args.cache / (e["symbol"] + ".parquet") for e in UNIVERSE]
    models = {}
    for tag, suffix in [("fast", ""), ("slow", "30")]:
        m = fit(paths[:53], suffix)
        obj = export(m)
        obj["clock"] = tag
        b = json.dumps(obj, separators=(",", ":"), allow_nan=False).encode("ascii")
        (args.out / (tag + ".json")).write_bytes(b)
        print(tag, sha256(b).hexdigest(), flush=True)
        models[tag] = (m, obj)
    samples = 0
    rows = []
    for path in paths[53:]:
        x = pd.read_parquet(path)
        z = augment(x[x.day >= 20230701].reset_index(drop=True))
        if z.empty:
            continue
        for tag, (m, obj) in models.items():
            z[tag] = m.predict(z[COLUMNS])
            sub = z[COLUMNS].iloc[::41]
            check = [score(obj, a) for a in sub.itertuples(index=False, name=None)]
            np.testing.assert_allclose(z[tag].iloc[::41], check, atol=1e-10, rtol=0)
            samples += len(sub)
        rows.append(
            z[
                [
                    "symbol",
                    "day",
                    "minute",
                    "side",
                    "mid",
                    "step",
                    "pressure",
                    "early",
                    "late",
                    "early30",
                    "late30",
                    "fast",
                    "slow",
                ]
            ]
        )
    q = pd.concat(rows, ignore_index=True)
    if q.duplicated(["symbol", "day", "minute", "side"]).any():
        raise ValueError("Duplicate anchor")
    q.to_parquet(args.out / "paired.parquet", index=False)
    print(len(q), samples, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
