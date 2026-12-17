"""Budgeted day-end review of entity-level Chinese financial news sentiment."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from corpus import load, period, prepare
from model import Classifier
from run import output

KINDS = ("semantic", "dual", "plain")
BUDGETS = (1, 2, 5, 10, 20)


def priority(predictions):
    """Higher means more urgent. Margins are not probabilities."""
    tone = predictions["semantic"]["tone"]
    gap = predictions["semantic"]["gap"]
    conflicts = sum((predictions[k]["tone"] != tone).astype(float) for k in KINDS[1:])
    return {"margin": -gap, "conflict": -gap + 0.5 * conflicts}


def queues(days, score, capacity):
    if capacity < 1 or len(days) != len(score) or not np.isfinite(score).all():
        raise ValueError("Invalid input")
    groups = defaultdict(list)
    for i, day in enumerate(days):
        groups[day].append(i)
    selected = np.zeros(len(days), bool)
    for ids in groups.values():
        picks = sorted(ids, key=lambda i: (-score[i], i))[:capacity]
        selected[picks] = True
    return selected


def measure(days, wrong, flags, subset):
    day, index = np.unique(np.asarray(days)[subset], return_inverse=True)
    e = wrong[subset]
    f = flags[subset]
    n = np.bincount(index)
    errors = np.bincount(index, weights=e)
    reviewed = np.bincount(index, weights=f)
    found = np.bincount(index, weights=e & f)
    random = errors * reviewed / n
    # Resample publication days, keeping all stories and paired budgets together.
    ids = np.random.default_rng(711).integers(len(day), size=(3000, len(day)))
    delta = (found - random)[ids].sum(1)
    denominator = reviewed[ids].sum(1)
    lo, hi = np.quantile(
        delta[denominator > 0] / denominator[denominator > 0], [0.025, 0.975]
    )
    return {
        "n": len(e),
        "days": len(day),
        "errors": int(e.sum()),
        "reviewed": int(f.sum()),
        "caught": int((e & f).sum()),
        "random_expected": random.sum(),
        "review_share": f.mean(),
        "coverage": (e & f).sum() / e.sum() if e.any() else None,
        "precision": (e & f).sum() / f.sum() if f.any() else None,
        "auto_accuracy": 1 - e[~f].mean() if (~f).any() else None,
        "lift_lo": lo,
        "lift_hi": hi,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    stories, _ = prepare(load(args.cache))
    rows = []
    for split in ["dev", "test"]:
        train = [
            r
            for r in stories
            if period(r.day) == "train" or (split == "test" and period(r.day) == "dev")
        ]
        hold = [r for r in stories if period(r.day) == split]
        assert max(r.day for r in train) < min(r.day for r in hold)
        texts = [(r.title, r.body) for r in hold]
        pred = {k: Classifier(k).fit(train).predict(texts) for k in KINDS}
        days = [r.day for r in hold]
        wrong = pred["semantic"]["tone"] != np.array([r.tone for r in hold])
        groups = {"all": np.ones(len(hold), bool)}
        if split == "test":
            groups["outside_feb"] = np.array(
                [not d.startswith("2023-02") for d in days]
            )
            groups["unseen"] = np.array([not r.seen for r in hold])
        if split == "dev":
            cutoff = np.quantile(pred["semantic"]["gap"], 0.15)
        scores = priority(pred)
        scores["capped"] = scores["margin"]
        for method, score in scores.items():
            for capacity in BUDGETS:
                flags = queues(days, score, capacity)
                if method == "capped":
                    flags &= pred["semantic"]["gap"] <= cutoff
                for group, subset in groups.items():
                    rows.append(
                        dict(
                            split=split,
                            group=group,
                            method=method,
                            capacity=capacity,
                            **measure(days, wrong, flags, subset),
                        )
                    )
    args.out.mkdir(parents=True, exist_ok=True)
    output(args.out / "triage.csv", rows)


if __name__ == "__main__":
    main()
