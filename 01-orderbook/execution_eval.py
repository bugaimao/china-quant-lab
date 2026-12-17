"""Aggregate paired arrival shortfall. All directional comparisons include ties."""

import numpy as np
import pandas as pd


def totals(df, choice, early, late, penalty=100.0, slip=0.0):
    # True selects a delayed execution. Loss is implementation shortfall in bp.
    e = early.fillna(penalty).to_numpy()
    l = late.fillna(penalty).to_numpy() + slip * late.notna().to_numpy()
    selected = np.where(choice, l, e)
    delta = e - selected
    matched = early.notna().to_numpy() & late.notna().to_numpy()
    changes = matched & (np.abs(e - l) > 1e-7)
    right = changes & (choice == (l < e))
    failed = np.where(choice, late.isna(), early.isna())
    return pd.DataFrame(
        {
            "n": np.ones(len(df), dtype=int),
            "delayed": choice.astype(int),
            "wait_filled": (choice & ~failed).astype(int),
            "early_cost": e,
            "late_cost": l,
            "cost": selected,
            "saved": delta,
            "saved_late": l - selected,
            "saved_random": (e + l) / 2 - selected,
            "failed": failed.astype(int),
            "paired": matched.astype(int),
            "changed": changes.astype(int),
            "right": right.astype(int),
            "improves": (delta > 1e-7).astype(int),
            "worsens": (delta < -1e-7).astype(int),
            "valid_save": delta * matched,
            "amount": df.mid.to_numpy() * 500,
            "cash_save": delta * df.mid.to_numpy() * 500 / 1e4,
        }
    )


def report(x):
    z = pd.DataFrame(index=x.index)
    z["orders"] = x.n.astype(int)
    for key in [
        "early_cost",
        "late_cost",
        "cost",
        "saved",
        "saved_late",
        "saved_random",
        "delayed",
        "wait_filled",
        "failed",
        "improves",
        "worsens",
    ]:
        z[key] = x[key] / x.n
    z["failed_n"] = x.failed.astype(int)
    z["paired_n"] = x.paired.astype(int)
    z["changed_n"] = x.changed.astype(int)
    z["correct_n"] = x.right.astype(int)
    z["accuracy"] = x.right / x.changed.replace(0, np.nan)
    z["matched_saving"] = x.valid_save / x.paired.replace(0, np.nan)
    z["notional_saving"] = 1e4 * x.cash_save / x.amount
    return z


def interval(x, length=5, reps=3000):
    """Resample contiguous dates jointly for both directions and all symbols."""
    x = x.sort_index()
    rng = np.random.default_rng(41)
    start = rng.integers(len(x), size=(reps, (len(x) + length - 1) // length))
    idx = ((start[:, :, None] + np.arange(length)) % len(x)).reshape(reps, -1)[
        :, : len(x)
    ]
    return np.quantile(
        x.saved.to_numpy()[idx].sum(1) / x.n.to_numpy()[idx].sum(1), [0.025, 0.975]
    )


def evaluate(models, paths, out, name, l1, full):
    out.mkdir(parents=True, exist_ok=True)
    records, groups, coverage = [], [], []
    for path in paths:
        x = pd.read_parquet(path)
        sel = (
            x.day.between(20230101, 20230630)
            if name == "diagnostic"
            else x.day >= 20230701
        )
        z = x.loc[sel].reset_index(drop=True)
        coverage.append([path.stem, x.anchors.iloc[0], len(x) // 2, len(z) // 2])
        if z.empty:
            continue
        score = models["full"].predict(z[full])
        wait = score > 0
        variants = {
            "full": wait,
            "early": np.zeros(len(z), bool),
            "late": np.ones(len(z), bool),
            "imbalance": z.pressure.to_numpy() < 0,
            "l1": models["l1"].predict(z[l1]) > 0,
        }
        for spec, choice in variants.items():
            t = totals(z, choice, z.early, z.late)
            daily = t.groupby(z.day).sum()
            daily["model"] = spec
            records.append(daily.reset_index())
            if spec == "full":
                for key, by in [
                    ("symbol", z.symbol),
                    ("month", z.day // 100),
                    ("side", z.side),
                    ("spread", z.spread.clip(upper=3)),
                    ("board", z.symbol.str[:2]),
                ]:
                    block = t.groupby(by).sum().rename_axis("value").reset_index()
                    block["group"] = key
                    groups.append(block)
        for spec, suffix, penalty, slip in [
            ("lag30", "30", 100, 0),
            ("depth25", "25", 100, 0),
            ("miss0", "", 0, 0),
            ("miss500", "", 500, 0),
            ("slip05", "", 100, 0.5),
            ("slip1", "", 100, 1),
        ]:
            t = totals(z, wait, z["early" + suffix], z["late" + suffix], penalty, slip)
            daily = t.groupby(z.day).sum()
            daily["model"] = spec
            records.append(daily.reset_index())
    pd.DataFrame(
        coverage,
        columns=["symbol", "available_slots_all", "eligible_slots_all", "eval_slots"],
    ).to_csv(out / "coverage.csv", index=False)
    daily = pd.concat(records, ignore_index=True).groupby(["model", "day"]).sum()
    agg = daily.groupby(level=0).sum()
    scores = report(agg)
    for key in agg.index:
        scores.loc[key, ["lo", "hi"]] = interval(daily.loc[key])
    scores.to_csv(out / "metrics.csv")
    parts = pd.concat(groups, ignore_index=True).groupby(["group", "value"]).sum()
    slices = report(parts)
    slices.to_csv(out / "groups.csv")
    compare = []
    for name2 in ("early", "late", "imbalance", "l1"):
        delta = daily.loc["full"].copy()
        delta["saved"] = daily.loc[name2].cost - delta.cost
        compare.append([name2, delta.saved.sum() / delta.n.sum(), *interval(delta)])
    pd.DataFrame(compare, columns=["baseline", "saving", "lo", "hi"]).to_csv(
        out / "paired.csv", index=False
    )
    for _, part in parts.groupby(level=0):
        np.testing.assert_allclose(part.sum(), agg.loc["full"], atol=1e-5)
    print(
        name,
        scores[["orders", "cost", "saved", "lo", "hi", "accuracy", "failed"]].round(5),
        flush=True,
    )
