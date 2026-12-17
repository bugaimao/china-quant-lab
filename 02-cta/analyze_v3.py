"""Reconstruct attribution, block intervals, HAC regressions and yearly influence."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from replay_v3 import experiments
from run_v2 import MASKS

PERIODS = {
    "forward": ("2019", "2025"),
    "extension": ("2026", "2026"),
    "combined": ("2019", "2026"),
}
ANN = 242


def hac(y, x, lag):
    """OLS and Bartlett Newey-West errors, with finite-sample degrees of freedom correction."""
    a = np.column_stack([np.ones(len(x)), x])
    if np.linalg.matrix_rank(a) != a.shape[1]:
        raise ValueError("Singular factor matrix")
    inv = np.linalg.inv(a.T @ a)
    coef = inv @ a.T @ y
    resid = y - a @ coef
    u = a * resid[:, None]
    middle = u.T @ u
    for j in range(1, lag + 1):
        cross = u[j:].T @ u[:-j]
        middle += (1 - j / (lag + 1)) * (cross + cross.T)
    cov = inv @ middle @ inv * len(y) / (len(y) - a.shape[1])
    return (
        coef,
        np.sqrt(np.maximum(np.diag(cov), 0)),
        1 - resid @ resid / np.sum((y - y.mean()) ** 2),
    )


def bounds(values, block):
    n = len(values)
    starts = np.random.default_rng(994).integers(0, n, (3000, int(np.ceil(n / block))))
    # Prefix sums give the exact same circular draws without allocating days x draws panels.
    if block > n:
        raise ValueError("Block exceeds sample")
    lengths = np.minimum(block, n - block * np.arange(starts.shape[1]))
    totals = np.r_[0.0, np.cumsum(np.tile(values, 2))]
    means = (totals[starts + lengths] - totals[starts]).sum(axis=1) / n
    return np.quantile(means, [0.025, 0.975])


def metrics(r):
    nav = (1 + r).cumprod()
    return {
        "total": nav.iloc[-1] - 1,
        "cagr": nav.iloc[-1] ** (12 / len(r.resample("ME"))) - 1,
        "sharpe": r.mean() / r.std() * np.sqrt(ANN),
        "max_dd": (nav / nav.cummax().clip(lower=1) - 1).min(),
        "volatility": r.std() * np.sqrt(ANN),
    }


def analyze(daily, ops):
    overview, coefficients, industry, yearly, mechanisms = [], [], [], [], []
    for window, (a, b) in PERIODS.items():
        sample = daily.loc[a:b]
        for key, model, omit, stress in experiments():
            control = key.replace(model, "long", 1)
            r = sample[key]
            benchmark = sample[control]
            spread = r - benchmark
            stats = ops.loc[(ops.strategy == key) & ops.year.between(int(a), int(b))]
            if stats.days.sum() != len(r):
                raise ValueError("Operation totals misaligned")
            lo, hi = bounds(spread.to_numpy(), 20)
            low, high = bounds(spread.to_numpy(), 60)
            overview.append(
                {
                    "period": window,
                    "strategy": key,
                    "benchmark": control,
                    **metrics(r),
                    "turnover": stats.turnover.sum() * 12 / len(r.resample("ME")),
                    "rejected": stats.rejected.sum(),
                    "daily_bp": spread.mean() * 1e4,
                    "lo20": lo * 1e4,
                    "hi20": hi * 1e4,
                    "lo60": low * 1e4,
                    "hi60": high * 1e4,
                    "te": spread.std() * np.sqrt(ANN),
                }
            )
        for key in ("screen", "soft"):
            active = sample[key] - sample.long
            factors = pd.DataFrame(
                {
                    "market": sample.long,
                    "allocation": sample.allocation - sample.long,
                    "trend": sample.trend - sample.long,
                }
            )
            for names in (
                ["market"],
                ["market", "trend"],
                ["market", "allocation", "trend"],
            ):
                for lag in (20, 60):
                    exposure, se, r2 = hac(
                        active.to_numpy(), factors[names].to_numpy(), lag
                    )
                    coefficients.append(
                        {
                            "period": window,
                            "strategy": key,
                            "factors": "+".join(names),
                            "lag": lag,
                            "alpha_year": exposure[0] * ANN,
                            "low": (exposure[0] - 1.96 * se[0]) * ANN,
                            "high": (exposure[0] + 1.96 * se[0]) * ANN,
                            "t": exposure[0] / se[0],
                            "r2": r2,
                            **dict(zip(names, exposure[1:])),
                        }
                    )
            pieces = sample[[f"{key}.{name}" for name in MASKS]]
            np.testing.assert_allclose(pieces.sum(axis=1), active, atol=1e-11)
            for col in pieces:
                industry.append(
                    {
                        "period": window,
                        "strategy": key,
                        "group": col.split(".")[1],
                        "daily_bp": pieces[col].mean() * 1e4,
                        "annual_arithmetic": ANN * pieces[col].mean(),
                    }
                )
        components = {
            "allocation_vs_long": sample.allocation - sample.long,
            "screen_vs_allocation": sample.screen - sample.allocation,
            "screen_vs_trend": sample.screen - sample.trend,
            "soft_vs_screen": sample.soft - sample.screen,
        }
        for term, r in components.items():
            low, high = bounds(r.to_numpy(), 20)
            lo60, hi60 = bounds(r.to_numpy(), 60)
            mechanisms.append(
                {
                    "period": window,
                    "term": term,
                    "daily_bp": r.mean() * 1e4,
                    "lo20": low * 1e4,
                    "hi20": high * 1e4,
                    "lo60": lo60 * 1e4,
                    "hi60": hi60 * 1e4,
                }
            )
    panel = daily.loc["2019":"2025"]
    for key in ("screen", "soft"):
        active = panel[key] - panel.long
        for year, section in panel.groupby(panel.index.year):
            delta = section[key] - section.long
            yearly.append(
                {
                    "strategy": key,
                    "year": year,
                    "days": len(section),
                    "strategy_return": (1 + section[key]).prod() - 1,
                    "benchmark_return": (1 + section.long).prod() - 1,
                    "daily_bp": delta.mean() * 1e4,
                    "without_year_bp": active.loc[active.index.year != year].mean()
                    * 1e4,
                    "sum_daily_contribution": delta.sum() / active.sum(),
                }
            )
    return {
        name: pd.DataFrame(records)
        for name, records in [
            ("summary", overview),
            ("regressions", coefficients),
            ("industry", industry),
            ("years", yearly),
            ("mechanisms", mechanisms),
        ]
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results_v3"))
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    root = args.results
    daily = pd.read_csv(root / "daily.csv", parse_dates=["date"], index_col="date")
    ops = pd.read_csv(root / "operations.csv")
    if (
        daily.index.has_duplicates
        or not daily.index.is_monotonic_increasing
        or daily.isna().any().any()
    ):
        raise ValueError("Invalid paired calendar")
    tables = analyze(daily, ops)
    for name, table in tables.items():
        path = root / (name + ".csv")
        if args.verify:
            pd.testing.assert_frame_equal(
                table, pd.read_csv(path), check_dtype=False, rtol=1e-7, atol=1e-9
            )
        else:
            table.to_csv(path, index=False, float_format="%.12g")
    print("Attribution tables checked" if args.verify else "Attribution tables written")


if __name__ == "__main__":
    main()
