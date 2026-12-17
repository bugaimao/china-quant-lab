"""Expanding annual folds with an inner forward window for two loss functions."""

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import GammaRegressor, LinearRegression

from features import FULL, HAR, NOW, load

BASE = ["HAR", "HAR_AM", "Tree_AM", "Tree_full"]
NAMES = BASE + ["Gamma_AM", "Risk", "Contest"]


def forecasts(train, test):
    pred = pd.DataFrame(index=test.index)
    for name, columns in zip(BASE[:2], [HAR, NOW]):
        # A log-linear HAR with in-sample smearing for the variance mean.
        X = np.log1p(train[columns])
        fit = LinearRegression().fit(X, np.log(train.target))
        bias = np.mean(train.target / np.exp(fit.predict(X)))
        pred[name] = np.exp(fit.predict(np.log1p(test[columns]))) * bias
    for name, columns in zip(BASE[2:], [NOW, FULL]):
        fit = lgb.LGBMRegressor(
            objective="gamma",
            n_estimators=140,
            learning_rate=0.04,
            num_leaves=9,
            min_child_samples=100,
            reg_lambda=2,
            random_state=41,
            n_jobs=2,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
        fit.fit(train[columns], train.target)
        pred[name] = fit.predict(test[columns])
    gamma = GammaRegressor(alpha=0.001, max_iter=500, tol=1e-7)
    gamma.fit(np.log1p(train[NOW]), train.target)
    pred["Gamma_AM"] = gamma.predict(np.log1p(test[NOW]))
    return pred.clip(lower=1)


def qlike(y, f):
    ratio = y / f
    return ratio - np.log(ratio) - 1


def weights(val):
    # The same two candidate models are combined on variance or volatility scale.
    a, b, y = [val[c].to_numpy() for c in ["HAR_AM", "Tree_full", "target"]]
    risk, contest = [], []
    for w in np.linspace(0, 1, 21):
        var = w * a + (1 - w) * b
        scale = np.mean(y / var)
        risk.append((np.mean(qlike(y, scale * var)), w, scale))
        rel = (w * np.sqrt(a) + (1 - w) * np.sqrt(b)) / np.sqrt(y)
        rel = rel[y > 1]
        k = rel.mean() / np.mean(rel**2)
        contest.append((np.mean((1 - k * rel) ** 2), w, k))
    return min(risk)[1:], min(contest)[1:]


def walk(z, first=2020, last=2025):
    folds, params = {}, []
    for year in range(first - 2, last + 1):
        train = z[z.date.dt.year < year]
        test = z[z.date.dt.year == year]
        assert train.date.max() < test.date.min()
        f = forecasts(train, test)
        f[["date", "code", "target"]] = test[["date", "code", "target"]]
        if year >= first:
            (w, s), (u, k) = weights(pd.concat([folds[year - 2], folds[year - 1]]))
            f["Risk"] = s * (w * f.HAR_AM + (1 - w) * f.Tree_full)
            f["Contest"] = (
                k * (u * np.sqrt(f.HAR_AM) + (1 - u) * np.sqrt(f.Tree_full))
            ) ** 2
            params.append([year, len(train), len(test), w, s, u, k])
        folds[year] = f
    return (
        pd.concat([folds[y] for y in range(first, last + 1)]),
        pd.DataFrame(
            params,
            columns=[
                "year",
                "train",
                "test",
                "risk_w",
                "risk_scale",
                "contest_w",
                "contest_scale",
            ],
        ),
    )


def scores(df):
    y = df.target
    out = {}
    for model in NAMES:
        f = df[model]
        pct = (1 - np.sqrt(f / y)) ** 2
        out[model] = [
            len(y),
            qlike(y, f).mean(),
            np.sqrt(pct[y > 1].mean()),
            f.mean() / y.mean(),
            np.abs(np.sqrt(f) - np.sqrt(y)).mean(),
            (y <= 1).sum(),
            np.sqrt(pct.mean()),
        ]
    return pd.DataFrame(
        out,
        index=[
            "n",
            "qlike",
            "rmspe",
            "var_ratio",
            "mae_bp",
            "excluded_pct",
            "floor_rmspe",
        ],
    ).T.rename_axis("model")


def bootstrap(df, blocks=20, reps=2000):
    # Resample dates jointly across all stocks and models; keep date-level counts.
    rows = []
    for loss, model, ref in [
        ("qlike", "Risk", "HAR_AM"),
        ("qlike", "Risk", "Gamma_AM"),
        ("qlike", "Risk", "Tree_AM"),
        ("qlike", "Tree_full", "Tree_AM"),
        ("rmspe", "Contest", "HAR_AM"),
        ("rmspe", "Contest", "Risk"),
    ]:

        def values(name, loss=loss):
            if loss == "qlike":
                return qlike(df.target, df[name])
            return (1 - np.sqrt(df[name] / df.target)) ** 2

        use = df.target > 1 if loss == "rmspe" else df.target.notna()
        d = (
            pd.DataFrame(
                {
                    "m": values(model).where(use, 0),
                    "b": values(ref).where(use, 0),
                    "n": use.astype(int),
                }
            )
            .groupby(df.date)
            .sum()
        )
        rng = np.random.default_rng(2026)
        ind = rng.integers(len(d), size=(reps, int(np.ceil(len(d) / blocks))))
        idx = ((ind[:, :, None] + np.arange(blocks)) % len(d)).reshape(reps, -1)[
            :, : len(d)
        ]
        m, b, n = [d[col].to_numpy()[idx].sum(axis=1) for col in ["m", "b", "n"]]
        delta = (m - b) / n if loss == "qlike" else np.sqrt(m / n) - np.sqrt(b / n)
        rows.append([loss, model, ref, *np.quantile(delta, [0.025, 0.975])])
    return pd.DataFrame(rows, columns=["loss", "model", "ref", "p025", "p975"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--include-inactive", action="store_true")
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    z = load(args.data, active_only=not args.include_inactive)
    eligible = z.dropna(subset=FULL + ["target"]).copy()
    audit = pd.DataFrame(
        {
            "observed": z.groupby("code").size(),
            "eligible": eligible.groupby("code").size(),
            "below_floor": eligible.target.lt(1).groupby(eligible.code).sum(),
        }
    )
    audit.to_csv(out / "coverage.csv")
    eligible["target"] = eligible.target.clip(lower=1)
    df, params = walk(eligible)
    params.to_csv(out / "folds.csv", index=False)
    table = scores(df)
    print(table, df.date.nunique())
    table.to_csv(out / "metrics.csv")
    for name, key in [("year", df.date.dt.year.rename("year")), ("stock", df.code)]:
        df.groupby(key).apply(scores).to_csv(out / (name + ".csv"))
    bootstrap(df).to_csv(out / "paired.csv", index=False)
    scores(df[df.target > 1]).to_csv(out / "positive.csv")
    from plot import draw

    draw(out)


if __name__ == "__main__":
    main()
