import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

from shfe_data import check
from engine import ANN, ROOTS, prepare, simulate

SCENARIOS = {
    "blend": {}, "trend": {"kind": "trend"}, "carry": {"kind": "carry"},
    "long": {"kind": "long"}, "no_band": {"band": 0}, "lag_2": {"lag": 2},
    "fee_0": {"fee_bp": 0}, "fee_4": {"fee_bp": 4}, "fee_8": {"fee_bp": 8},
    "10_day": {"cadence": 10}, "gap_2pct": {"limit": .02}
}
WINDOWS = {"initial": (2016, 2018), "forward": (2019, 2025), "A": (2019, 2021),
           "B": (2022, 2023), "C": (2024, 2025), "all": (2016, 2025)}


def metrics(x):
    nav = (1 + x.net).cumprod()
    years = x.index.year.nunique()
    return dict(days=len(x), cagr=nav.iloc[-1]**(1 / years) - 1,
                annual_vol=x.net.std() * np.sqrt(ANN),
                sharpe=x.net.mean() / x.net.std() * np.sqrt(ANN),
                max_dd=(nav / nav.cummax().clip(lower=1.) - 1).min(),
                annual_turnover=x.turnover.sum() / years,
                annual_cost=(x.gross - x.net).sum() / years,
                avg_exposure=x.exposure.mean(), peak_exposure=x.exposure.max(),
                rolls=x.rolls.sum(), rejected=x.rejected.sum())


def equity_plot(samples, out):
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True,
                                 gridspec_kw={"height_ratios": [2.5, 1]}, layout="constrained")
    for key, color in zip(["blend", "trend", "carry", "long"],
                          ["#075c52", "#cb622b", "#43669e", "#777777"]):
        y = samples[key]
        nav = (1 + y.net).cumprod()
        ax.plot(nav, color=color, lw=1.9 if key == "blend" else 1., label=key.title())
        if key == "blend":
            bx.fill_between(nav.index, nav / nav.cummax().clip(lower=1.) - 1, 0, color=color)
    ax.set_title("SHFE  /  Net equity after 2 bp per side", loc="left", weight="bold")
    ax.set_ylabel("Growth of 1")
    bx.set_ylabel("Blend drawdown")
    bx.yaxis.set_major_formatter(mtick.PercentFormatter(1, decimals=0))
    for axis in [ax, bx]:
        axis.axvspan(nav.index[0], pd.Timestamp("2019-01-01"), color="#9b9180", alpha=.11)
        axis.spines[["right", "top", "left"]].set_visible(False)
        axis.grid(axis="y", alpha=.24)
        axis.margins(x=.005)
    ax.legend(frameon=False, ncol=4, fontsize=9)
    bx.set_xlabel("Shaded region: initial period (2016–18)   /   Rolling evaluation: 2019–25")
    fig.savefig(out / "equity.png", dpi=165)
    plt.close(fig)


def attribution(samples, out):
    """Link returns to peak equity so that root contributions sum to drawdown."""
    frame = samples["blend"].loc["2019":"2025"]
    nav = (1 + frame.net).cumprod()
    high = nav.cummax().clip(lower=1.)
    trough = (nav / high).idxmin()
    peak = nav.loc[:trough].idxmax()
    if nav.at[peak] < 1.:
        peak = nav.index[0] - pd.Timedelta(days=1)
    part = frame.loc[(frame.index > peak) & (frame.index <= trough)]
    scale = (1 + part.net).cumprod().shift(fill_value=1.)
    by_root = part[ROOTS].mul(scale, axis=0).sum()
    drawdown = (nav / high - 1).min()
    if not np.isclose(by_root.sum(), drawdown):
        raise ArithmeticError("Drawdown does not reconcile")
    pd.DataFrame([dict(peak=peak.date(), trough=trough.date(), days=len(part),
                       drawdown=drawdown, **by_root.to_dict())]).to_csv(
        out / "drawdown.csv", index=False, float_format="%.9f")


def bootstrap(samples, out):
    """Circular moving blocks; retain date alignment for all strategies."""
    rng = np.random.default_rng(314159)
    base = samples["blend"].net.loc["2019":"2025"]
    size = len(base)
    rows = []
    for length in (20, 60):
        starts = rng.integers(0, size, (3000, int(np.ceil(size / length))))
        idx = (starts[:, :, None] + np.arange(length)) % size
        idx = idx.reshape(len(starts), -1)[:, :size]
        for key in ("trend", "carry", "long"):
            other = samples[key].net.reindex(base.index)
            diff = (base - other).to_numpy() * ANN
            low, high = np.quantile(diff[idx].mean(axis=1), [.025, .975])
            rows.append(dict(benchmark=key, block=length, mean_diff=diff.mean(),
                             low=low, high=high))
    pd.DataFrame(rows).to_csv(out / "paired.csv", index=False, float_format="%.8f")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    out = args.results
    out.mkdir(exist_ok=True, parents=True)
    data = pd.read_csv(args.cache / "panel.csv.gz", parse_dates=["date"])
    check(data)
    market = prepare(data)
    market.coverage.to_csv(out / "coverage.csv", index_label="root")
    samples = {}
    stats = []
    for scenario, params in SCENARIOS.items():
        x = simulate(market, liquidate=False, **params)
        samples[scenario] = x
        for window, (a, b) in WINDOWS.items():
            section = x.loc[str(a):str(b)]
            stats.append(dict(scenario=scenario, window=window, **metrics(section)))
    table = pd.DataFrame(stats)
    table.to_csv(out / "metrics.csv", index=False, float_format="%.8f")
    print(table.loc[table.window.eq("forward")].round(4).to_string(index=False))
    blend = samples["blend"]
    annual = pd.DataFrame([dict(year=y, **metrics(g),
                               **g[ROOTS].sum().to_dict()) for y, g in blend.groupby(blend.index.year)])
    annual.to_csv(out / "annual.csv", index=False, float_format="%.8f")
    monthly = pd.DataFrame({k: (1 + v.net).resample("ME").prod() - 1
                            for k, v in samples.items()})
    monthly.to_csv(out / "monthly.csv", float_format="%.8f")
    attribution(samples, out)
    bootstrap(samples, out)
    equity_plot(samples, out)


if __name__ == "__main__":
    main()
