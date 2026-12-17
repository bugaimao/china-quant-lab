"""Report plot from aggregate budget tables."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(folder):
    data = pd.read_csv(folder / "budget.csv")
    annual = data[
        (data.model == "Risk")
        & (data.cap == 12)
        & data.window.str.fullmatch("[0-9]{4}")
    ]
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(11.5, 4.2), layout="constrained", sharey=True
    )
    x = np.arange(len(annual))
    for ax, c1, c2, label1, label2, title in [
        (
            a,
            annual.saved,
            annual.redeemed,
            "Saved",
            "Redeemed",
            "Slots shifted across days",
        ),
        (b, annual.lost, annual.added, "Lost", "Added", "Events detected"),
    ]:
        ax.barh(x, -c1, color="#be6235", label=label1)
        ax.barh(x, c2, color="#146d68", label=label2)
        ax.axvline(0, color="#404b50", lw=0.8)
        for i, (f, g) in enumerate(zip(c1, c2, strict=True)):
            ax.text(-f - 0.7, i, str(f), va="center", ha="right", fontsize=9)
            ax.text(g + 0.7, i, str(g), va="center", ha="left", fontsize=9)
        ax.set_yticks(x, annual.window.tolist()[:-1] + ["2026*"])
        ax.set_xticks([])
        ax.set_title(title, loc="left", color="#152f35", pad=12)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.margins(x=0.12, y=0.06)
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=2, frameon=False
        )
    a.invert_yaxis()
    fig.suptitle(
        "Lunch alerts   /   Risk ranking held fixed, reserve capped at 12       * 2026 through July",
        color="#152f35",
        fontsize=13,
        fontweight="bold",
        ha="left",
        x=0.015,
    )
    fig.savefig(folder / "budget.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results_v3"))
    plot(p.parse_args().out)
