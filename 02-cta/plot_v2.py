"""Build a reproducible exhibit using only the public aggregate results."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results_v2"))
    root = parser.parse_args().results
    monthly = pd.read_csv(root / "monthly.csv", index_col=0, parse_dates=[0]).loc["2019":]
    acc = pd.read_csv(root / "accuracy.csv")
    acc = acc[(acc.model == "relative") & (acc.window != "forward")]
    years = [str(a) for a in range(2019, 2026)] + ["extension"]
    acc = acc.set_index("window").loc[years]
    attrib = pd.read_csv(root / "attribution.csv", index_col=0)
    ink, green, orange, grey = "#182a3a", "#08756f", "#c25836", "#6c7c8e"
    fig = plt.figure(figsize=(11, 7), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=.14, wspace=.08)
    a, b, c = (fig.add_subplot(place) for place in (grid[0,:],grid[1,0],grid[1,1]))
    for ax in (a,b,c):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=ink, labelsize=9)
        ax.grid(axis="y", alpha=.20)
        ax.set_axisbelow(True)
    a.set_title("Month-end equity  /  12 commodities, 2 bp per side", loc="left", color=ink,
                fontsize=13, weight="bold", pad=10)
    for key,label,color in [("relative","Relative curve",green),("blend","V1 blend",orange),
                            ("long","Always long",grey)]:
        y = monthly[key].copy()
        y.loc[pd.Timestamp("2018-12-31")] = 0.
        a.plot((1 + y.sort_index()).cumprod(), color=color, lw=2.1, label=label)
    a.axvspan(pd.Timestamp("2026-01-01"), monthly.index[-1], color=grey, alpha=.12)
    a.legend(loc="upper left", ncol=3, frameon=False, fontsize=9)
    a.margins(x=.008)
    a.set_ylabel("Growth of 1", color=ink)
    b.set_title("5-day rank IC  /  95% block intervals", loc="left", weight="bold", color=ink, pad=8)
    xi = np.arange(len(acc))
    b.axhline(0, color=grey, lw=.8)
    b.errorbar(xi, acc.rank_ic, yerr=[acc.rank_ic-acc.ic_lo,acc.ic_hi-acc.rank_ic],
               fmt="o", color=green, lw=1.4, capsize=3.5)
    b.set_xticks(xi, [a[2:] for a in years[:-1]]+["26*"])
    b.set_xlabel("Year   /   * Jan to Nov 2026", labelpad=8, color=ink)
    c.set_title("2026 Jan to Nov  /  P&L by product", loc="left", weight="bold", color=ink, pad=8)
    s = attrib.loc["extension"].iloc[5:].sort_values()
    c.bar(s.index.str.upper(), s, color=[green if v>0 else orange for v in s])
    c.yaxis.set_major_locator(mtick.MultipleLocator(.04))
    c.yaxis.set_major_formatter(mtick.PercentFormatter(1,decimals=0))
    c.text(len(s)-1,s.iloc[-1]+.005,f"{s.iloc[-1]:.2%}",ha="center",color=green,weight="bold",fontsize=9)
    c.set_ylim(-.04, .17)
    c.set_xlabel("Contribution to starting equity", labelpad=8, color=ink)
    fig.savefig(root / "diagnostics.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
