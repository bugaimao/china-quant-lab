"""Audit published aggregate identities offline and plot the two holdout signals."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def audit(table):
    def require(ok, msg):
        if not ok:
            raise ValueError(msg)

    keys = ["group", "period", "case"]
    require(
        len(table) == 4 * 3 * 17 and not table.duplicated(keys).any(),
        "unexpected panel",
    )
    eq = np.testing.assert_allclose
    eq(table.attempts + table.blocked_after_failure, table.signals)
    eq(table.entered + table.no_fill, table.attempts)
    require(
        (table.signals <= table.eligible).all()
        and (table.eligible <= table.stock_days).all(),
        "coverage",
    )
    require((table.unclosed + table.delayed_exit <= table.entered).all(), "exit count")
    require((table.drawdown_cny <= 0).all(), "drawdown sign")
    n = table.attempts > 0
    eq(table.net_bp[n], table.pnl_cny[n] / table.attempts[n] / 2, atol=1e-6)
    require((table.gross_bp[n] >= table.net_bp[n]).all(), "negative fee")
    require(
        (
            table.win_pct_entered.fillna(0) <= table.direction_pct_entered.fillna(0)
        ).all(),
        "hit rate",
    )
    for _, g in table.groupby(["group", "period"]):
        g = g.set_index("case")
        require(len(g) == 17, "missing scenario")
        for primary, shocks in [
            ("main", ["impact_2bp", "commission_5bp", "stress_rebuy"]),
            ("continuation", ["buy_impact_2bp", "buy_commission_5bp", "buy_stress"]),
        ]:
            for shock in shocks:
                for field in ["attempts", "entered", "unclosed", "signals", "no_fill"]:
                    eq(g.loc[primary, field], g.loc[shock, field])
                require(
                    g.loc[primary, "pnl_cny"] >= g.loc[shock, "pnl_cny"],
                    "cost monotonicity",
                )
    for _, g in table[table.case == "main"].groupby("period"):
        require(
            g.loc[g.group == "pooled", "stock_days"].iloc[0]
            == g.loc[g.group != "pooled", "stock_days"].sum(),
            "inconsistent quote-day count",
        )
    print("Coverage, inventory, cash, cost, and partition checks passed.")


def chart(table, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selected = table[(table.group == "holdout") & (table.period == "test")].set_index(
        "case"
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained", sharex=True)
    fig.suptitle(
        "Inventory overlay   /   236 held-out stocks, 2023 H2",
        fontsize=15,
        fontweight="bold",
        color="#15344b",
    )
    names = [
        "Base",
        "30 s delay",
        "Half depth",
        "2 bp impact",
        "Mark only",
        "40% reserve",
    ]
    groups = [
        (
            "Sell rally, buy back",
            "#14605d",
            ["main", "lag30", "half_depth", "impact_2bp", "mark_only", "stress_rebuy"],
        ),
        (
            "Buy strength, sell old shares",
            "#ad532b",
            [
                "continuation",
                "buy_lag30",
                "buy_half_depth",
                "buy_impact_2bp",
                "buy_mark_only",
                "buy_stress",
            ],
        ),
    ]
    for ax, (label, color, cases) in zip(axes, groups, strict=True):
        ax.axvline(0, color="#677c90", linestyle="--", linewidth=1)
        for j, case in enumerate(cases):
            r = selected.loc[case]
            ax.plot(
                [r.ci_lo, r.ci_hi],
                [j, j],
                lw=2.4,
                color=color,
                alpha=0.6,
                solid_capstyle="round",
            )
            ax.scatter(r.net_bp, j, s=38, color=color)
            ax.annotate(
                f"{r.net_bp:+.1f}",
                (r.net_bp, j),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )
        ax.set_yticks(range(len(names)), names)
        ax.set_ylim(len(names) - 0.55, -0.72)
        ax.set_title(label, fontsize=12, pad=9)
        ax.set_xlabel("Net bp per attempt   /   95% block interval")
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", alpha=0.18)
        ax.tick_params(length=0, pad=5)
    fig.savefig(path, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    data = pd.read_csv(args.out / "overlay.csv")
    audit(data)
    chart(data, args.out / "sensitivity.png")
