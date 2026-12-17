"""Execution break-even under an extra cost per completed deferral."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent / "execution_results"


def main():
    fig, ax = plt.subplots(figsize=(8.8, 3.8), layout="constrained")
    grid = np.arange(0, 2.001, 0.005)
    ax.axhline(0, color="#738188", lw=1)
    ax.axvline(1, color="#adbbc0", ls="--", lw=1)
    for folder, key, label, color in [
        ("hurdle", "hurdle", "1 bp hurdle", "#007465"),
        ("replication", "full", "Original", "#ac5231"),
    ]:
        with (ROOT / folder / "metrics.csv").open() as f:
            table = {r["model"]: r for r in csv.DictReader(f)}
        intercept = float(table[key]["saved"])
        slope = float(table[key]["wait_filled"])
        y = intercept - slope
        np.testing.assert_allclose(y, float(table["slip1"]["saved"]))
        ax.plot(
            grid,
            intercept - slope * grid,
            color=color,
            lw=2.6,
            label=f"{label}    /    break-even {intercept / slope:.2f} bp",
        )
        ax.plot(1, y, "o", color=color)
        ax.annotate(
            f"{y:+.4f} bp",
            (1, y),
            (10, 6),
            textcoords="offset points",
            color=color,
            weight="bold",
        )
    ax.set(
        xlim=(0, 2),
        ylim=(-0.8, 0.37),
        xlabel="Additional cost per completed wait (bp)",
        ylabel="Mean saving per order (bp)",
    )
    ax.legend(frameon=False, loc="lower left")
    ax.grid(axis="y", lw=0.5, alpha=0.25)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig(ROOT / "cost.png", dpi=200)


if __name__ == "__main__":
    main()
