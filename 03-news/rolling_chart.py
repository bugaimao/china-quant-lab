"""Offline accounting checks and a reviewer capacity chart."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_results(folder):
    with (folder / "rolling.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    stats = {(r["dedup"], r["sample"], int(r["cap"]), r["method"]): r for r in rows}
    if len(stats) != len(rows):
        raise ValueError("Repeated review scenario")
    for mode in ["reference", "text"]:
        for cap in (1, 2, 5):
            for sample in ["all", "2022", "2023"]:
                base = stats[mode, sample, cap, "margin"]
                for method in ["random", "margin", "views", "carry"]:
                    r = stats[mode, sample, cap, method]
                    for key in ["reviewed", "errors", "n", "minutes", "days"]:
                        np.testing.assert_allclose(float(base[key]), float(r[key]))
                    np.testing.assert_allclose(
                        float(r["caught"]), float(r["coverage"]) * int(r["errors"])
                    )
                    if int(r["caught_late"]) > int(r["delayed"]):
                        raise ValueError("More delayed catches than reviews")
                    for key in ["reviewed", "caught", "n", "errors", "days"]:
                        v = sum(
                            float(stats[mode, str(y), cap, method][key])
                            for y in [2022, 2023]
                        )
                        np.testing.assert_allclose(
                            v, float(stats[mode, "all", cap, method][key])
                        )
    return stats


def plot(stats, path):
    names = ["Random expectation", "Margin", "Three views", "3-day queue"]
    methods = ["random", "margin", "views", "carry"]

    def get(m, c, k):
        return float(stats["reference", "all", c, m][k])

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    fig.suptitle(
        "Sentiment review    /    Quarterly replay, 2022–23",
        fontweight="bold",
        fontsize=15,
        color="#16324a",
    )
    caught = np.array([get(m, 2, "caught") for m in methods])
    late = np.array([get(m, 2, "caught_late") for m in methods])
    left.barh(
        names,
        caught - late,
        color=["#8696a4", "#135e60", "#135e60", "#135e60"],
        height=0.56,
    )
    left.barh(
        names,
        late,
        left=caught - late,
        color="#d98237",
        height=0.56,
        label="Deferred, up to 2 days",
    )
    for i, x in enumerate(caught):
        left.text(x + 1.4, i, f"{x:.2f}" if i == 0 else f"{int(x)}", va="center")
    left.invert_yaxis()
    left.set_xlim(0, caught.max() * 1.17)
    left.set_title(
        "Errors in 256 reviews  /  up to 2 per day", loc="left", pad=14, fontsize=11
    )
    left.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.1))
    for m, label, col, style in zip(
        methods,
        names,
        ["#8696a4", "#135e60", "#7d7097", "#d98237"],
        ["--", "-", "-.", "-"],
        strict=True,
    ):
        right.plot(
            [get(m, c, "minutes") / 60 for c in [1, 2, 5]],
            [100 * get(m, c, "coverage") for c in [1, 2, 5]],
            color=col,
            label=label,
            marker="o",
            ls=style,
        )
    right.set_title("Share of 355 errors found (%)", loc="left", pad=14, fontsize=11)
    right.set_xlabel("Total analyst hours at 3 minutes per review")
    right.set_ylim(bottom=0)
    right.legend(frameon=False, loc="upper left", fontsize=8)
    for a in (left, right):
        a.spines[:].set_visible(False)
        a.grid(axis="x", alpha=0.18)
        a.set_axisbelow(True)
        a.tick_params(length=0, pad=6)
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results"))
    folder = p.parse_args().out
    plot(read_results(folder), folder / "review_budget.png")
