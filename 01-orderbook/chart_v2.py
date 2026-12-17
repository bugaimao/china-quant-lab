"""Plot confidence, coverage, and execution diagnostics from aggregate CSV files."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

TEAL = "#006d68"
ORANGE = "#b44a15"
BLUE = "#2a5195"
INK = "#152d38"


def plot(folder):
    table = pd.read_csv(folder / "bins.csv")
    table = table[table.model == "BookNet"]
    samples = sorted(table["sample"].unique(), reverse=True)
    fig, axes = plt.subplots(
        len(samples),
        3,
        figsize=(13, 3.7 * len(samples) + 0.8),
        squeeze=False,
        layout="constrained",
    )
    for k, sample in enumerate(samples):
        t = table[table["sample"] == sample].sort_values("bin")
        x = np.arange(len(t))
        a, b, c = axes[k]
        a.bar(x, t.coverage, color=BLUE, width=0.7, alpha=0.88)
        a.set_ylabel(
            "Systematic sample" if sample == "systematic" else "Replication sample",
            fontweight="bold",
            color=INK,
            labelpad=12,
        )
        b.plot(x, t.hit, "o-", color=TEAL, label="All observations")
        b.plot(x, t.moving_hit, "s--", color=BLUE, label="Price changed")
        b.set_ylim(0, 0.84)
        b.legend(loc="lower right", frameon=False, fontsize=9)
        c.axhline(0, color="#79919d", linewidth=0.8)
        c.plot(x, t.gross_bp, "o-", color=TEAL, label="Midquote")
        c.plot(x, t.net_bp, "s--", color=ORANGE, label="After spread")
        c.legend(loc="lower right", frameon=False, fontsize=9)
        for ax in (a, b, c):
            ax.spines[:].set_visible(False)
            ax.grid(axis="y", color="#dde4e7", linewidth=0.7)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, pad=6, labelsize=9)
            ax.set_xticks(x, t.bin, rotation=28, ha="right")
            if ax is not c:
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for ax, title in zip(
        axes[0],
        ["Coverage", "Directional hit rate", "Signed 15s move (bp)"],
        strict=True,
    ):
        ax.set_title(title, loc="left", color=INK, pad=10)
    fig.suptitle(
        "BookNet   /   2023 H2   •   Score bands fixed on 2023 H1 validation stocks",
        x=0.012,
        ha="left",
        color=INK,
        fontweight="bold",
        fontsize=15,
    )
    fig.savefig(folder / "confidence.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results_v2"))
    plot(parser.parse_args().out)
