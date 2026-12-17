"""Growth of one unit under identical simulated order constraints."""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

if __name__ == "__main__":
    folder = Path(__file__).parent / "results_v2"
    df = pd.read_csv(
        folder / "guarded_daily.csv", index_col="date", parse_dates=True
    ).loc["2019":]
    nav = (1 + df[["screen", "long"]]).cumprod()
    fig, ax = plt.subplots(figsize=(8.8, 3.8), layout="constrained")
    ax.axvspan(pd.Timestamp("2026-01-01"), df.index[-1], color="#e4eeec")
    for col, label, color in [
        ("screen", "Exclude bottom three", "#007465"),
        ("long", "All twelve long", "#a25332"),
    ]:
        ax.plot(nav.index, nav[col], lw=1.55, color=color, label=label)
    ax.grid(axis="y", lw=0.5, alpha=0.3)
    ax.legend(frameon=False, loc="upper left")
    ax.set(xlim=(nav.index[0], nav.index[-1]), ylabel="Net asset value   /   start = 1")
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig(folder / "guarded.png", dpi=200)
