"""Recalculate paired block intervals and partition identities from public sums."""

from pathlib import Path

import numpy as np
import pandas as pd

from clock_study import estimates


def verify():
    root = Path(__file__).parent
    folder = root / "results_v3"
    daily = pd.read_csv(folder / "daily.csv")
    groups = pd.read_csv(folder / "groups.csv")
    scores = pd.read_csv(folder / "metrics.csv").set_index("rule")
    old = (
        pd.read_csv(root / "execution_results/hurdle/metrics.csv")
        .set_index("model")
        .loc["slip1"]
    )
    assert set(scores.index) == {"average", "original", "joint", "tick", "early"}
    np.testing.assert_allclose(scores.loc["original", "fast"], old.saved, atol=1e-10)
    base = daily[daily.rule == "original"].set_index("day").mix
    for name, row in scores.iterrows():
        d = daily[daily.rule == name].drop(columns="rule").set_index("day")
        assert d.index.equals(base.index) and not d.index.has_duplicates
        np.testing.assert_allclose(d.mix, (d.fast + d.slow) / 2, atol=1e-8)
        np.testing.assert_allclose(d.mix, d.shock + d.tick_cost, atol=1e-8)
        np.testing.assert_allclose(d.delta, d.mix - base, atol=1e-8)
        for k, v in estimates(d).items():
            np.testing.assert_allclose(row[k], v, atol=1e-10, rtol=1e-9)
        splits = groups[groups.rule == name].groupby("cut")
        assert splits.size().to_dict() == {
            "flow": 3,
            "month": 6,
            "stock": 232,
            "side": 2,
            "session": 2,
        }
        for _, tab in splits:
            np.testing.assert_allclose(
                tab[d.columns].sum(), d.sum(), atol=1e-7, rtol=1e-9
            )
    controls = pd.read_csv(folder / "controls.csv")
    assert set(controls.rule) == {"average", "joint", "tick"}
    for r in controls.itertuples():
        assert r.waits == r.retained + r.extra == scores.at[r.rule, "waits"]
        assert r.removed + r.retained == scores.at["original", "waits"]
        np.testing.assert_allclose(
            r.matched + r.timing, scores.at[r.rule, "mix"], atol=1e-10
        )
    print(
        "Verified",
        len(base),
        "sessions, 5 policies, two latency scenarios, 3 quota controls",
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    verify()
