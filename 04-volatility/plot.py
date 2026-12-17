"""Rebuild the chart from aggregated CSV files alone."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter


def draw(folder):
    df = pd.read_csv(folder / "year.csv")
    colors = {"HAR_AM": "#728097", "Risk": "#00796b", "Contest": "#c25319"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    for ax, field, title in zip(
        axes,
        ["qlike", "rmspe", "var_ratio"],
        [
            "Variance loss  /  QLIKE",
            "Volatility error  /  RMSPE",
            "Forecast ÷ realized variance",
        ],
    ):
        if field == "var_ratio":
            ax.axhline(1, ls="--", lw=1, color="#9aa8b8")
        for model, color in colors.items():
            f = df[df.model == model]
            ax.plot(f.year, f[field], color=color, label=model, marker="o", lw=2, ms=4)
        if field != "qlike":
            ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_xticks(f.year, [str(y)[-2:] for y in f.year])
        ax.set_title(title, loc="left", fontsize=11, pad=12, fontweight="bold")
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", alpha=0.23)
        ax.tick_params(length=0, pad=7, colors="#455468", labelsize=9)
    fig.subplots_adjust(top=0.72, bottom=0.21, left=0.055, right=0.98, wspace=0.27)
    fig.text(
        0.05,
        0.88,
        "One forecast horizon, two calibration targets",
        weight="bold",
        fontsize=17,
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.98, 0.955),
        ncol=3,
        frameon=False,
    )
    fig.text(
        0.05,
        0.055,
        "A-shares    /    January 2020 – December 2025    /    Annual forward folds    /    RMSPE excludes realized volatility ≤ 1 bp.",
        color="#455468",
    )
    fig.savefig(folder / "calibration.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    draw(Path("results"))
