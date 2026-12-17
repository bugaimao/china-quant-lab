"""Quarterly news replay with bounded reviewer capacity and expiry."""

import argparse
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from corpus import load, prepare
from model import Classifier
from run import output

VIEWS = ["semantic", "plain", "title"]
MINUTES = 3
OLD_CUTOFF = 0.6543720768067182


def split(rows):
    for y in [2022, 2023]:
        for m in [1, 4, 7, 10]:
            first = date(y, m, 1)
            end = date(y + (m == 10), m % 12 + 3 if m < 10 else 1, 1)
            cutoff = (first - timedelta(days=7)).isoformat()
            fit = [x for x in rows if x.day < cutoff]
            test = [x for x in rows if first.isoformat() <= x.day < end.isoformat()]
            if test:
                yield f"{y}Q{1 + (m - 1) // 3}", fit, test


def support(score, primary):
    """A dissenting view assigns a negative gap to the primary prediction."""
    selected = np.arange(len(primary)), primary
    other = score.copy()
    other[selected] = -np.inf
    return score[selected] - other.max(axis=1)


def scores(train, test):
    mats = []
    y = np.array([x.tone for x in train])
    for view in VIEWS:
        encoder = Classifier(view)
        train_x = encoder.features([(x.title, x.body) for x in train], fit=True)
        test_x = encoder.features([(x.title, x.body) for x in test])
        fit = LinearSVC(
            C=2, class_weight="balanced", random_state=42, max_iter=5000, dual=True
        ).fit(train_x, y)
        mats.append(fit.decision_function(test_x))
    idx = mats[0].argmax(axis=1)
    gap = [support(s, idx) for s in mats]
    return fit.classes_[idx], gap[0], np.average(gap, axis=0, weights=[2, 1, 1])


@dataclass
class Panel:
    day: np.ndarray
    wrong: np.ndarray
    unseen: np.ndarray
    margin: np.ndarray
    mixed: np.ndarray


def forward(rows, mode):
    docs = []
    folds = []
    for q, train, test in split(rows):
        assert train[-1].day < test[0].day
        codes = {x.code for x in train}
        true = [x.tone for x in test]
        pred, gap, blend = scores(train, test)
        for x, c, m, k in zip(test, pred, gap, blend, strict=True):
            docs.append((x.day, x.tone != c, x.code not in codes, m, k))
        folds.append(
            {
                "dedup": mode,
                "quarter": q,
                "n_fit": len(train),
                "last_fit_date": train[-1].day,
                "n": len(test),
                "days": len({x.day for x in test}),
                "errors": int((pred != true).sum()),
                "macro_f1": f1_score(
                    true,
                    pred,
                    labels=["正面", "负面", "中立"],
                    average="macro",
                    zero_division=0,
                ),
            }
        )
        print(mode, q, len(train), len(test), flush=True)
    return Panel(*(np.array(a) for a in zip(*docs, strict=True))), folds


def queue(day, rank, cap, age_limit=0):
    """Output delay in calendar days, -1 when unselected. Year-end clears the pool."""
    if (
        cap < 1
        or len(rank) != len(day)
        or not np.isfinite(rank).all()
        or np.any(day[1:] < day[:-1])
    ):
        raise ValueError("Input must be finite, aligned and chronological")
    delay = np.full(len(day), -1, dtype=int)
    col = day.astype("datetime64[D]").astype(int)
    pool = []
    for d in np.unique(col):
        today = np.flatnonzero(col == d)
        pool = [
            i
            for i in pool
            if d - col[i] <= age_limit and day[i][:4] == day[today[0]][:4]
        ]
        pool.extend(today)
        pool.sort(key=lambda i: (rank[i] + 0.15 * (d - col[i]), i))
        k = min(cap, len(today))
        for i in pool[:k]:
            delay[i] = d - col[i]
        pool = pool[k:]
    return delay


def paired(day, diff, error):
    _, idx = np.unique(day, return_inverse=True)
    e = np.bincount(idx, weights=error)
    delta = np.bincount(idx, weights=diff)
    n = e.size
    rng = np.random.default_rng(21)
    starts = rng.integers(n, size=(2000, (n + 4) // 5, 1))
    ix = ((starts + np.arange(5)) % n).reshape(2000, -1)[:, :n]
    denom = e[ix].sum(1)
    valid = denom > 0
    if not valid.any():
        return [np.nan, np.nan]
    return np.quantile(100 * delta[ix].sum(1)[valid] / denom[valid], [0.025, 0.975])


def ratio(a, b):
    return a / b if b else np.nan


def evaluate(x, mode):
    days = x.day
    _, ix, n = np.unique(days, return_inverse=True, return_counts=True)
    per_day = n[ix]
    y23 = days >= "2023"
    masks = {
        "all": np.ones(len(days), bool),
        "2022": ~y23,
        "2023": y23,
        "2023_ex_feb": y23 & ~np.char.startswith(days, "2023-02"),
        "unseen": x.unseen,
        "busy": per_day >= 10,
    }
    results = []
    for cap in (1, 2, 5):
        random = np.minimum(cap / per_day, 1.0)
        choices = {
            "margin": queue(days, x.margin, cap),
            "views": queue(days, x.mixed, cap),
            "carry": queue(days, x.margin, cap, age_limit=2),
        }
        ref = choices["margin"] >= 0
        choices["old_limit"] = np.where(ref & (x.margin <= OLD_CUTOFF), 0, -1)
        for label, mask in masks.items():
            err = x.wrong[mask]
            day = days[mask]
            for method, delay in [("random", None), *choices.items()]:
                if method == "old_limit" and label not in ["2023", "2023_ex_feb"]:
                    continue
                used = (
                    random[mask] if delay is None else (delay[mask] >= 0).astype(float)
                )
                caught = used * err
                count = used.sum()
                total = caught.sum()
                delayed = (
                    delay[mask] > 0 if delay is not None else np.zeros(len(err), bool)
                )
                row = {
                    "dedup": mode,
                    "sample": label,
                    "cap": cap,
                    "method": method,
                    "n": len(day),
                    "days": len(np.unique(day)),
                    "errors": int(err.sum()),
                    "reviewed": count,
                    "caught": total,
                    "delayed": int(delayed.sum()),
                    "caught_late": int((delayed & err).sum()),
                    "minutes": MINUTES * count,
                    "minutes_per_error": ratio(MINUTES * count, total),
                    "precision": ratio(total, count),
                    "coverage": ratio(total, err.sum()),
                    "auto_accuracy": 1 - ratio(err.sum() - total, len(err) - count),
                }
                for name, base in [("margin", ref), ("random", random)]:
                    diff = caught - base[mask] * err
                    row[name + "_pp"] = 100 * ratio(diff.sum(), err.sum())
                    lo, hi = paired(day, diff, err)
                    row[name + "_low"] = lo
                    row[name + "_high"] = hi
                results.append(row)
                if cap == 2 and label in ["all", "2023"]:
                    print(
                        mode,
                        label,
                        method,
                        len(day),
                        err.sum(),
                        count,
                        total,
                        row["coverage"],
                        row["margin_low"],
                        row["margin_high"],
                        flush=True,
                    )
    return results


@threadpool_limits.wrap(limits=2)
def run(cache, out):
    docs = load(cache)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    stats = []
    for mode in ["reference", "text"]:
        stories, _ = prepare(docs, mask_reference_company=(mode == "reference"))
        x, folds = forward(stories, mode)
        rows.extend(evaluate(x, mode))
        stats.extend(folds)
    output(out / "rolling.csv", rows)
    output(out / "quarters.csv", stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    run(args.cache, args.out)
