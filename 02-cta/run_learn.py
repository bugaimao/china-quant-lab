"""Scoring audit and explicitly exploratory walk-forward model."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data_v2 import ALL
from engine import prepare, simulate
from learn import fit_and_replay
from run_v2 import summarize, WINDOWS
from shfe_data import check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--results", type=Path, default=Path("results_v2"))
    args = parser.parse_args()
    out = args.results
    out.mkdir(exist_ok=True, parents=True)
    data = pd.read_csv(args.cache / "expanded.csv.gz", parse_dates=["date"])
    check(data, ALL)
    m = prepare(data, ALL)
    samples, evaluations, audit = fit_and_replay(m, data)
    constant = simulate(m, kind="long", finish="2026-11-30", audit=True)
    for key, options in [("long", {}), ("long_lag2", {"lag": 2}), ("long_4", {"fee_bp": 4})]:
        samples[key] = simulate(m, kind="long", finish="2026-11-30", audit=True, **options)
    paired = []
    for option in ("", "_lag2", "_4"):
        diff = samples["screen" + option].net - samples["long" + option].net
        for window in ("forward", "extension", "combined"):
            rng = np.random.default_rng(994)
            a, b = WINDOWS[window]
            x = diff.loc[a:b].to_numpy()
            starts = rng.integers(0, len(x), (3000, int(np.ceil(len(x)/20))))
            idx = (starts[:, :, None] + np.arange(20)) % len(x)
            means = x[idx.reshape(3000,-1)[:, :len(x)]].mean(axis=1)
            lo, hi = np.quantile(means, [.025,.975])
            paired.append(dict(strategy="screen"+option, window=window, daily_mean=x.mean(),
                               daily_low=lo, daily_high=hi))
    pd.DataFrame(paired).to_csv(out / "screen_paired.csv", index=False, float_format="%.9f")
    stats = []
    for name, x in samples.items():
        for window, (a, b) in WINDOWS.items():
            if window == "initial":
                continue
            stats.append(dict(strategy=name, window=window, **summarize(x.loc[a:b], constant)))
    for filename, df in [("accuracy", evaluations), ("coefficients", audit),
                         ("learn_metrics", pd.DataFrame(stats))]:
        df.to_csv(out / f"{filename}.csv", index=False, float_format="%.9f")
    monthly = pd.DataFrame({key:(1 + x.net).resample("ME").prod() - 1 for key, x in samples.items()})
    monthly.loc["2019":].to_csv(out / "learn_monthly.csv", float_format="%.9f")
    print(evaluations.loc[evaluations.window.isin(["forward", "extension"])].round(4))
    stats = pd.DataFrame(stats)
    print(stats.loc[stats.window.isin(["forward","extension"]),
                    ["strategy","window","cumulative","cagr","sharpe","max_dd","beta","month_win"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
