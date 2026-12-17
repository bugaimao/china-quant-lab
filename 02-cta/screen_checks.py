"""Matched long controls for post-hoc low-quartile filtering, with beta intervals."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data_v2 import ALL
from engine import ANN, prepare, simulate
from learn import screened_target
from run_v2 import MASKS, WINDOWS, signal, summarize
from shfe_data import check


def beta_interval(a, b):
    """Re-estimate beta in each paired moving-block resample."""
    n = len(a)
    rng = np.random.default_rng(994)
    starts = rng.integers(0, n, (3000, int(np.ceil(n/20))))
    idx = ((starts[:, :, None] + np.arange(20)) % n).reshape(3000, -1)[:, :n]
    betas, alphas, diffs = [], [], []
    for chunk in np.array_split(idx, 15):
        y, x = a[chunk], b[chunk]
        xm, ym = x.mean(axis=1), y.mean(axis=1)
        xc = x - xm[:, None]
        beta = (xc * y).sum(axis=1) / (xc ** 2).sum(axis=1)
        betas.extend(beta)
        alphas.extend((ym - beta * xm) * ANN)
        diffs.extend(ym - xm)
    lo, hi = np.quantile(betas, [.025, .975])
    al, ah = np.quantile(alphas, [.025, .975])
    dl, dh = np.quantile(diffs, [.025, .975])
    return dict(beta_lo=lo, beta_hi=hi, alpha_lo=al, alpha_hi=ah, daily_lo=dl, daily_hi=dh)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--results", type=Path, default=Path("results_v2"))
    args = parser.parse_args()
    args.results.mkdir(exist_ok=True, parents=True)
    panel = pd.read_csv(args.cache / "expanded.csv.gz", parse_dates=["date"])
    check(panel, ALL)
    m = prepare(panel, ALL)
    s = signal(m.slope)
    scenarios = {"full": {}, "lag2": {"lag": 2}, "fee4": {"fee_bp": 4},
                 "fee8": {"fee_bp": 8}, "vol_cap": {"volume_fraction": .001}}
    scenarios.update({f"drop_{g}": {} for g in MASKS})
    result = []
    for scenario, options in scenarios.items():
        keep = np.ones(len(ALL), dtype=bool)
        if scenario.startswith("drop_"):
            keep &= ~MASKS[scenario[5:]]
        def replay(filtered):
            def weights(t, history):
                return screened_target(s[t], history, keep, filtered)
            return simulate(m, audit=True, finish="2026-11-30", weights_at=weights, **options)

        screen, constant = replay(True), replay(False)
        for window in ("forward", "extension", "combined", "A", "B", "C"):
            a, b = WINDOWS[window]
            x, y = screen.loc[a:b], constant.loc[a:b]
            first, second = summarize(x, y), summarize(y, y)
            bounds = beta_interval(x.net.to_numpy(), y.net.to_numpy()) if window in (
                "forward","extension","combined") else {}
            row = dict(case=scenario, window=window, universe=int(keep.sum()),
                       screen_return=first["cumulative"], long_return=second["cumulative"],
                       screen_cagr=first["cagr"], long_cagr=second["cagr"],
                       screen_sharpe=first["sharpe"], long_sharpe=second["sharpe"],
                       screen_max_dd=first["max_dd"], long_max_dd=second["max_dd"],
                       beta=first["beta"], alpha=first["annual_intercept"],
                       daily_mean=(x.net - y.net).mean(), participation=first["max_volume_fraction"],
                       **bounds)
            result.append(row)
    table = pd.DataFrame(result)
    table.to_csv(args.results / "screen_checks.csv", index=False, float_format="%.9f")
    print(table.loc[table.window.eq("forward")].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
