"""Plot only aggregate evaluation metrics. All figures derive from CSV files."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(folder):
    metrics = pd.read_csv(folder / "metrics.csv")
    costs = pd.read_csv(folder / "costs.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.8), layout="constrained")
    order = [
        "Imbalance",
        "Linear",
        "Tree-L1",
        "Tree-L10",
        "Net-last",
        "Net-L1",
        "BookNet",
    ]
    y = np.arange(len(order))
    for group, color, label in [
        ("test", "#096B68", "5 seen names"),
        ("transfer", "#CA6B25", "1 unseen name"),
    ]:
        m = metrics[metrics.split == group].set_index("model").loc[order]
        axes[0].scatter(m.loss, y, label=label, color=color, s=55)
    axes[0].set_title("Three-class log loss   /   lower is better", loc="left", pad=12)
    c = costs[costs.split == "test"].set_index("model").loc[order]
    for field, label, color in [
        ("paired_bp", "0s", "#096B68"),
        ("delayed_bp", "+15s", "#CA6B25"),
    ]:
        axes[1].scatter(c[field], y, color=color, s=55, label=label)
    axes[1].axvline(0, color="#849498", lw=0.9, zorder=0)
    axes[1].set_title(
        "Signed 15s midquote move   /   bp, seen names", loc="left", pad=12
    )
    for ax in axes:
        ax.set_yticks(y, order)
        ax.invert_yaxis()
        ax.margins(y=0.13, x=0.09)
        ax.tick_params(length=0, pad=6)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#e5ebeb")
        ax.set_axisbelow(True)
        ax.legend(
            frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.10)
        )
    fig.suptitle(
        "Shenzhen    /    2023 H2    •    Out-of-time quote forecasts",
        fontsize=15,
        fontweight="bold",
        color="#152d38",
        x=0.01,
        ha="left",
    )
    fig.savefig(folder / "benchmark.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path("results"))
