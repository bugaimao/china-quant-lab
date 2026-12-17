"""Independent second-panel test of a one-basis-point delay hurdle."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from execution import FULL, SIZE, UNIVERSE
from execution_eval import interval, report, totals

COLUMNS = FULL + ["width_bp", "participation"]


def augment(z):
    z = z.copy()
    z["width_bp"] = z.spread * 100 / z.mid
    z["participation"] = SIZE / np.expm1(z.opposite)
    # Remove binary round-off at zero and match training precision at inference.
    for key in ("step", "sweep"):
        z.loc[z[key].abs() < 1e-8, key] = 0.0
    return z.astype(dict.fromkeys(COLUMNS, "float32"))


def fit(paths, suffix=""):
    if suffix not in ("", "30"):
        raise ValueError("Unsupported clock")
    rows = []
    for p in paths:
        z = pd.read_parquet(
            p, columns=FULL + ["mid", "day", "early" + suffix, "late" + suffix]
        )
        z = augment(z[z.day < 20230701])
        z["y"] = (
            z["early" + suffix].fillna(100) - z["late" + suffix].fillna(100)
        ).clip(-50, 50)
        rows.append(z[COLUMNS + ["y"]].astype("float32"))
    train = pd.concat(rows, ignore_index=True)
    print("Train", len(train), flush=True)
    model = HistGradientBoostingRegressor(
        max_leaf_nodes=12,
        max_iter=100,
        min_samples_leaf=250,
        learning_rate=0.06,
        l2_regularization=5,
        early_stopping=False,
        random_state=17,
    )
    return model.fit(train[COLUMNS], train.y)


def placebo(z, wait):
    # Conditional on the number of deferrals per security-date-side, choose uniformly.
    chance = pd.Series(wait, index=z.index).groupby([z.day, z.side]).transform("mean")
    return (z.early.fillna(100) - z.late.fillna(100)) * chance


def study(cache, out):
    paths = [cache / (e["symbol"] + ".parquet") for e in UNIVERSE]
    model = fit(paths[:53])
    daily = []
    groups = []
    for p in paths[53:]:
        z = pd.read_parquet(p)
        z = augment(z[z.day >= 20230701].reset_index(drop=True))
        if z.empty:
            continue
        score = model.predict(z[COLUMNS])
        wait = score > 1
        for key, suffix, slip, penalty in [
            ("hurdle", "", 0, 100),
            ("slip05", "", 0.5, 100),
            ("slip1", "", 1, 100),
            ("lag30", "30", 0, 100),
            ("depth25", "25", 0, 100),
            ("miss500", "", 0, 500),
        ]:
            t = totals(z, wait, z["early" + suffix], z["late" + suffix], penalty, slip)
            if key == "hurdle":
                for kind, by in [
                    ("symbol", z.symbol),
                    ("month", z.day // 100),
                    ("side", z.side),
                    ("wait", wait.astype(int)),
                    (
                        "score",
                        np.digitize(score, [-1.0, 0.0, 1.0, 2.0, 4.0], right=True),
                    ),
                ]:
                    g = t.groupby(by).sum().rename_axis("value").reset_index()
                    g["group"] = kind
                    groups.append(g)
                t["placebo"] = placebo(z, wait)
            d = t.groupby(z.day).sum()
            d["model"] = key
            daily.append(d.reset_index())
    d = pd.concat(daily).groupby(["model", "day"]).sum()
    m = report(d.groupby(level=0).sum())
    for k in m.index:
        m.loc[k, ["lo", "hi"]] = interval(d.loc[k])
    x = d.loc["hurdle"].copy()
    x["saved"] -= x.placebo
    out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(
        [[x.placebo.sum() / x.n.sum(), x.saved.sum() / x.n.sum(), *interval(x)]],
        columns=["random_saving", "uplift", "lo", "hi"],
    ).to_csv(out / "placebo.csv", index=False)
    m.to_csv(out / "metrics.csv")
    report(pd.concat(groups).groupby(["group", "value"]).sum()).to_csv(
        out / "groups.csv"
    )
    print(m[["orders", "cost", "saved", "delayed", "lo", "hi"]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("data/execution"))
    p.add_argument("--out", type=Path, default=Path("execution_results/hurdle"))
    args = p.parse_args()
    with threadpool_limits(limits=2):
        study(args.cache, args.out)
