"""Guarded matched-pair replay. Both books use the same operational assumptions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data_v2 import ALL
from engine import ANN, prepare
from replay_orders import replay
from run_v2 import WINDOWS, signal
from shfe_data import check


def measure(frame):
    nav = (1 + frame.ret).cumprod()
    return {
        "return": nav.iloc[-1] - 1,
        "cagr": nav.iloc[-1] ** (12 / len(frame.resample("ME"))) - 1,
        "sharpe": np.sqrt(ANN) * frame.ret.mean() / frame.ret.std(),
        "max_dd": (nav / nav.cummax().clip(lower=1.0) - 1).min(),
        "rolls": frame.rolls.sum(),
        "rejected": frame.rejected.sum(),
        "blocked": frame.blocked.sum(),
    }


def paired(screen, control, block):
    if not screen.index.equals(control.index):
        raise ValueError("Unpaired dates")
    a, b = screen.ret.to_numpy(), control.ret.to_numpy()
    diff = a - b
    rng = np.random.default_rng(994)
    n = len(diff)
    starts = rng.integers(0, n, (3000, int(np.ceil(n / block))))
    idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(len(starts), -1)[:, :n]
    low, high = np.quantile(diff[idx].mean(axis=1), [0.025, 0.975])
    beta = np.cov(a, b)[0, 1] / np.var(b, ddof=1)
    return {
        "days": n,
        "block": block,
        "daily_mean": diff.mean(),
        "daily_low": low,
        "daily_high": high,
        "beta": beta,
        "annual_intercept": ANN * (a.mean() - beta * b.mean()),
        **{"screen_" + k: v for k, v in measure(screen).items()},
        **{"long_" + k: v for k, v in measure(control).items()},
    }


def verify(folder):
    daily = pd.read_csv(
        folder / "guarded_daily.csv", parse_dates=["date"], index_col="date"
    )
    summary = pd.read_csv(folder / "guarded_paired.csv")
    if daily.index.has_duplicates or not daily.index.is_monotonic_increasing:
        raise ValueError("Invalid paired daily index")
    if set(zip(summary.window, summary.block)) != {
        (w, b) for w in WINDOWS for b in (20, 60)
    }:
        raise ValueError("Missing paired windows")

    def extract(name):
        return daily.rename(
            columns={
                name: "ret",
                **{name + "_" + k: k for k in ("rolls", "rejected", "blocked")},
            }
        )

    for row in summary.to_dict("records"):
        a, b = WINDOWS[row["window"]]
        estimate = paired(
            extract("screen").loc[a:b], extract("long").loc[a:b], row["block"]
        )
        for key, value in estimate.items():
            np.testing.assert_allclose(value, row[key], atol=1e-10, rtol=1e-9)
    print(f"Verified {len(summary)} paired windows on {len(daily)} dates")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--results", type=Path, default=Path("results_v2"))
    p.add_argument(
        "--verify",
        action="store_true",
        help="Rebuild statistics from the aggregate daily results",
    )
    args = p.parse_args()
    if args.verify:
        verify(args.results)
        return
    panel = pd.read_csv(args.cache / "expanded.csv.gz", parse_dates=["date"])
    check(panel, ALL)
    m = prepare(panel, ALL)
    scores = signal(m.slope)
    screen = replay(m, scores, 1, True)
    baseline = replay(m, scores, 1, True, filter_low=False)
    rows = []
    for window, (start, end) in WINDOWS.items():
        for block in (20, 60):
            rows.append(
                {
                    "window": window,
                    **paired(screen.loc[start:end], baseline.loc[start:end], block),
                }
            )
    result = pd.DataFrame(rows)
    out = args.results
    out.mkdir(exist_ok=True, parents=True)
    daily = pd.DataFrame({"screen": screen.ret, "long": baseline.ret})
    for name, frame in (("screen", screen), ("long", baseline)):
        for key in ("rolls", "rejected", "blocked"):
            daily[name + "_" + key] = frame[key]
    if not np.isfinite(daily.to_numpy()).all():
        raise ValueError("Invalid daily net returns")
    daily.to_csv(out / "guarded_daily.csv", float_format="%.15g")
    result.to_csv(out / "guarded_paired.csv", index=False, float_format="%.12g")
    verify(out)
    print(
        result.loc[result.window.isin(["forward", "extension", "combined"])]
        .round(8)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
