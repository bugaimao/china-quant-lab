"""Run the pre-specified cross-sectional curve study, including matched controls."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_v2 import contributions, reconcile
from data_v2 import ALL
from engine import ANN, prepare, simulate
from shfe_data import MULT, check

GROUPS = {"precious": ("ag", "au"), "base": ("cu", "al", "zn", "pb", "ni", "sn"),
          "steel": ("rb", "hc"), "other": ("ru", "bu")}
MASKS = {key: np.array([r in group for r in ALL]) for key, group in GROUPS.items()}
WEIGHTS = [f"w_{root}" for root in ALL]
WINDOWS = {"initial": ("2016", "2018"), "forward": ("2019", "2025"),
           "A": ("2019", "2021"), "B": ("2022", "2023"), "C": ("2024", "2025"),
           "extension": ("2026", "2026"), "combined": ("2019", "2026")}
CONTROLS = ("relative", "blend", "long", "carry", "v1_10")


def signal(slope, adjustment=.5):
    short = slope.rolling(20, min_periods=15).mean()
    baseline = slope.rolling(120, min_periods=90).median()
    return np.tanh((short - adjustment * baseline) / .10).to_numpy()


def balance(scores, history, cap=.55, omit=None):
    """Downsize only. Never scale back up after applying name and industry limits."""
    ok = np.isfinite(scores)
    if omit is not None:
        ok &= ~MASKS[omit]
    if ok.sum() < 2:
        return np.zeros_like(scores)
    cov = np.cov(history, rowvar=False) * ANN
    cov = .75 * cov + .25 * np.diag(np.diag(cov))
    inv = 1 / np.maximum(np.sqrt(np.diag(cov)), .08)
    center = np.average(scores[ok], weights=inv[ok])
    raw = np.where(ok, scores - center, 0.) * inv
    if np.max(np.abs(raw)) < 1e-10:
        return np.zeros_like(raw)
    w = raw * (.10 / np.sqrt(raw @ cov @ raw))
    w = w.clip(-.30, .30)
    for mask in MASKS.values():
        w[mask] /= max(1., np.abs(w[mask]).sum() / cap)
    pos, neg = w > 0, w < 0
    long, short = w[pos].sum(), -w[neg].sum()
    budget = min(long, short, .75)
    if budget == 0:
        return np.zeros_like(w)
    w[pos] *= budget / long
    w[neg] *= budget / short
    return w


def summarize(x, benchmark):
    """Use a full calendar month as the smallest reporting unit."""
    r = x.net
    market = benchmark.net.reindex(r.index)
    monthly = (1 + r).resample("ME").prod() - 1
    weekly = (1 + r).resample("W-FRI").prod() - 1
    nav = (1 + r).cumprod()
    years = len(monthly) / 12
    beta = r.cov(market) / market.var()
    holdings = x.filter(regex=r"^w_")
    return dict(days=len(r), cagr=nav.iloc[-1]**(1 / years) - 1,
                annual_vol=r.std() * np.sqrt(ANN), sharpe=r.mean() / r.std() * np.sqrt(ANN),
                max_dd=(nav / nav.cummax().clip(lower=1.) - 1).min(),
                annual_turnover=x.turnover.sum() / years, annual_cost=(x.gross - r).sum() / years,
                avg_exposure=x.exposure.mean(), peak_exposure=x.exposure.max(),
                rolls=x.rolls.sum(), rejected=x.rejected.sum(), beta=beta,
                day_win=r.gt(0).mean(), month_win=monthly.gt(0).mean(), week_win=weekly.gt(0).mean(),
                cumulative=nav.iloc[-1] - 1, annual_intercept=(r.mean() - beta * market.mean()) * ANN,
                abs_net=holdings.sum(axis=1).abs().mean(), max_net=holdings.sum(axis=1).abs().max(),
                max_volume_fraction=x.participation.max(), days_above_1pct=x.participation.gt(.01).sum())


def paired(samples, start, end):
    """Paired circular block bootstrap of daily net returns. Not a second trading simulation."""
    rng = np.random.default_rng(4242)
    daily = pd.DataFrame({k: samples[k].net for k in CONTROLS}).loc[start:end]
    if daily.isna().any().any():
        raise ValueError("Dates misaligned")
    n = len(daily)
    rows = []
    for length in (20, 60):
        starts = rng.integers(0, n, (3000, int(np.ceil(n / length))))
        idx = (starts[:, :, None] + np.arange(length)) % n
        idx = idx.reshape(len(starts), -1)[:, :n]
        for key in (*CONTROLS[1:], "cash"):
            baseline = daily[key] if key != "cash" else 0.
            diff = (daily.relative - baseline).to_numpy() * ANN
            low, high = np.quantile(diff[idx].mean(axis=1), [.025, .975])
            rows.append(dict(benchmark=key, block=length, mean_diff=diff.mean(), low=low, high=high))
    return rows


def backtests(panel):
    opts = dict(finish="2026-11-30", audit=True)
    base = prepare(panel.loc[panel.root.isin(MULT)], MULT)
    original = simulate(base, **opts)
    del base
    market = prepare(panel, ALL)
    adjusted, raw = signal(market.slope), signal(market.slope, adjustment=0.)

    def run(scores=adjusted, cap=.55, omit=None, **kwargs):
        def target(t, history):
            return balance(scores[t], history, cap, omit)
        return simulate(market, weights_at=target, **opts, **kwargs)

    positions = {}
    samples = {"relative": run(position_log=positions)}
    ledger = reconcile(market, positions, samples["relative"])
    for key in ("blend", "long", "carry"):
        samples[key] = simulate(market, kind=key, **opts)
    samples["v1_10"] = original
    samples["no_cap"] = run(cap=np.inf)
    samples["no_history"] = run(scores=raw)
    samples["lag_2"] = run(lag=2)
    for cost in (0, 4, 8):
        samples[f"fee_{cost}"] = run(fee_bp=cost)
    for key in MASKS:
        samples[f"drop_{key}"] = run(omit=key)
    return samples, ledger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--results", type=Path, default=Path("results_v2"))
    args = parser.parse_args()
    out = args.results
    out.mkdir(exist_ok=True, parents=True)
    data = pd.read_csv(args.cache / "expanded.csv.gz", parse_dates=["date"])
    check(data, ALL)
    print("Rows, dates, contracts:", len(data), data.date.nunique(), data.code.nunique())
    samples, ledger = backtests(data)
    stats, annual, intervals = [], [], []
    for name, x in samples.items():
        for window, (a, b) in WINDOWS.items():
            row = summarize(x.loc[a:b], samples["long"])
            stats.append(dict(strategy=name, window=window, **row))
        for year, group in x.groupby(x.index.year):
            annual.append(dict(strategy=name, year=year, **summarize(group, samples["long"])))
    for key in ("forward", "combined"):
        for row in paired(samples, *WINDOWS[key]):
            intervals.append(dict(window=key, **row))
    table = pd.DataFrame(stats)
    def write(df, filename):
        df.to_csv(out / filename, index=False, float_format="%.9f")
    ledger.to_csv(out / "ledger.csv", index=False, float_format="%.3e")
    write(contributions(samples["relative"], GROUPS, WINDOWS), "attribution.csv")
    write(table, "metrics.csv")
    write(pd.DataFrame(annual), "annual.csv")
    write(pd.DataFrame(intervals), "paired.csv")
    returns = pd.DataFrame({k: (1 + v.net).resample("ME").prod() - 1 for k, v in samples.items()})
    write(returns.reset_index(), "monthly.csv")
    print(table.loc[table.window.isin(["forward","extension"]),
                    ["strategy","window","cumulative","cagr","sharpe","max_dd","beta","month_win"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
