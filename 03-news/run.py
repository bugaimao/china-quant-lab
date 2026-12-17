"""Forward evaluation, aggregate-only exports and a one-story demo."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from corpus import REV, SHA256, load, period, prepare, tickers
from model import TASKS, VARIANTS, Classifier

LABELS = {
    "event": ["股票", "股东", "经营", "财务", "合规信用", "融资投资", "管理"],
    "tone": ["正面", "负面", "中立"],
}


def score(y, p, t):
    return f1_score(y, p, labels=LABELS[t], zero_division=0, average="macro")


def truth(rows):
    return {t: np.array([getattr(x, t) for x in rows]) for t in TASKS}


def infer(train, pairs, kinds=VARIANTS):
    return {kind: Classifier(kind).fit(train).predict(pairs) for kind in kinds}


def choose(y, dev):
    return {t: max(dev, key=lambda k: score(y[t], dev[k][t], t)) for t in TASKS}


def metrics(y, p):
    a, b = TASKS
    both = (y[a] == p[a]) & (y[b] == p[b])
    return {
        "n": len(both),
        "event_macro_f1": score(y[a], p[a], a),
        "tone_macro_f1": score(y[b], p[b], b),
        "joint_accuracy": float(both.mean()),
    }


def table(split, y, preds):
    return [dict(split=split, model=k, **metrics(y, p)) for k, p in preds.items()]


def grouped_delta(rows, y, p, q, t, reps=2000):
    """Paired, fixed-model bootstrap at ticker level with equal cluster draw probabilities."""
    _, codes = np.unique([r.code for r in rows], return_inverse=True)
    n = codes.max() + 1
    labels = LABELS[t]
    k = len(labels)
    by_code = np.zeros((n, 2, k, k), dtype=np.int32)
    for j, pred in enumerate([p, q]):
        np.add.at(
            by_code,
            (codes, j, [labels.index(x) for x in y], [labels.index(x) for x in pred]),
            1,
        )
    rng = np.random.default_rng(729)
    diff = []
    for _ in range(reps):
        cm = by_code[rng.integers(n, size=n)].sum(axis=0)
        denom = cm.sum(axis=1) + cm.sum(axis=2)
        macro = (2 * cm.diagonal(axis1=1, axis2=2) / np.maximum(1, denom)).mean(axis=1)
        diff.append(macro[0] - macro[1])
    lo, hi = np.quantile(diff, [0.025, 0.975])
    return {
        "task": t,
        "codes": int(n),
        "reps": reps,
        "delta": score(y, p, t) - score(y, q, t),
        "low": lo,
        "high": hi,
    }


def output(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def error_tables(y, p):
    quality = []
    confusion = []
    for t in TASKS:
        labels = LABELS[t]
        cm = confusion_matrix(y[t], p[t], labels=labels)
        for i, label in enumerate(labels):
            hit = cm[i, i]
            actual = cm[i].sum()
            pred = cm[:, i].sum()
            quality.append(
                {
                    "task": t,
                    "label": label,
                    "n": actual,
                    "precision": hit / max(1, pred),
                    "recall": hit / max(1, actual),
                    "f1": 2 * hit / max(1, pred + actual),
                }
            )
            for j, other in enumerate(labels):
                confusion.append(
                    {"task": t, "actual": label, "predicted": other, "n": cm[i, j]}
                )
    return quality, confusion


def chart(path, results, confusion):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    fig, (ax, bx) = plt.subplots(
        1,
        2,
        figsize=(10, 4),
        gridspec_kw={"width_ratios": [1.35, 1]},
        layout="constrained",
    )
    fig.suptitle(
        "A-share news  /  2023 holdout", fontsize=16, fontweight="bold", color="#142f47"
    )
    scores = [r for r in results if r["split"] == "test" and r["model"] != "majority"]
    ix = np.arange(len(scores))
    for key, label, color, offset in [
        ("event_macro_f1", "Event", "#14605d", -0.16),
        ("tone_macro_f1", "Sentiment", "#d37b35", 0.16),
    ]:
        vals = [r[key] for r in scores]
        ax.scatter(vals, ix + offset, label=label, s=47, c=color)
        for y, x in zip(ix + offset, vals):
            ax.text(x + 0.005, y, f"{x:.3f}", va="center", fontsize=9)
    ax.set_xlim(
        min(r[k] for r in scores for k in ["event_macro_f1", "tone_macro_f1"]) - 0.02, 1
    )
    ax.set_yticks(ix, [r["model"].capitalize() for r in scores])
    ax.set_ylim(len(scores) - 0.45, -0.55)
    ax.grid(axis="x", alpha=0.2)
    ax.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, -0.09))
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.set_title("Macro F1 by model", loc="left", pad=14)
    cm = np.array([r["n"] for r in confusion if r["task"] == "tone"]).reshape(3, 3)
    rate = cm / cm.sum(axis=1, keepdims=True)
    bx.imshow(
        rate,
        cmap=LinearSegmentedColormap.from_list("teal", ["#f1f6f6", "#14605d"]),
        vmin=0,
        vmax=1,
    )
    for i, j in np.ndindex(cm.shape):
        bx.text(
            j,
            i,
            f"{cm[i, j]}\n{rate[i, j]:.1%}",
            ha="center",
            va="center",
            color="white" if rate[i, j] > 0.55 else "#142f47",
        )
    names = ["Positive", "Negative", "Neutral"]
    bx.set_xticks(range(3), names)
    bx.set_yticks(range(3), names)
    bx.set_xlabel("Predicted")
    bx.set_ylabel("Reference")
    bx.set_title("Selected sentiment model", pad=14)
    bx.spines[:].set_visible(False)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def review_stats(y, pred, cutoff):
    """Review low-margin sentiment predictions. A gap is not a probability."""
    review = pred["gap"] <= cutoff
    wrong = pred["tone"] != y
    return {
        "threshold": float(cutoff),
        "n": len(y),
        "errors": int(wrong.sum()),
        "flagged": int(review.sum()),
        "flagged_errors": int((review & wrong).sum()),
        "unflagged_accuracy": float((~wrong & ~review).sum() / max(1, (~review).sum())),
    }


def evaluate(rows, counts, out, title=None, body=""):
    def pairs(stories):
        return [(x.title, x.body) for x in stories]

    train, dev, test = (
        [x for x in rows if period(x.day) == k] for k in ["train", "dev", "test"]
    )
    valid = infer(train, pairs(dev))
    chosen = choose(truth(dev), valid)
    tone = chosen["tone"]
    cutoff = np.quantile(valid[tone]["gap"], 0.15)
    if title is not None:
        pred = infer(train + dev, [(title, body)], sorted(set(chosen.values())))
        answer = {t: str(pred[chosen[t]][t][0]) for t in TASKS}
        answer["review_tone"] = bool(pred[tone]["gap"][0] <= cutoff)
        print(json.dumps(answer, ensure_ascii=False))
        return
    out.mkdir(exist_ok=True, parents=True)
    preds = infer(train + dev, pairs(test))
    selected = {t: preds[chosen[t]][t] for t in TASKS}
    preds["selected"] = selected
    y = truth(test)
    results = table("dev", truth(dev), valid) + table("test", y, preds)
    for label, ix in [
        ("seen", [i for i, r in enumerate(test) if r.seen]),
        ("unseen", [i for i, r in enumerate(test) if not r.seen]),
        (
            "outside_feb",
            [i for i, r in enumerate(test) if not r.day.startswith("2023-02")],
        ),
    ]:
        results += table(
            label,
            {t: y[t][ix] for t in TASKS},
            {k: {t: preds[k][t][ix] for t in TASKS} for k in ["plain", "selected"]},
        )
    deltas = []
    for t in TASKS:
        for base in ("plain", "dual"):
            if chosen[t] != base:
                deltas.append(
                    dict(
                        base=base,
                        **grouped_delta(test, y[t], selected[t], preds[base][t], t),
                    )
                )
    quality, confusion = error_tables(y, selected)
    info = {
        "revision": REV,
        "sha256": SHA256,
        "flow": counts,
        "chosen": chosen,
        "date_range": {
            k: [part[0].day, part[-1].day]
            for k, part in [("train", train), ("dev", dev), ("test", test)]
        },
        "test_months": dict(Counter(x.day[:7] for x in test)),
        "test_codes": len({x.code for x in test}),
        "unseen_codes": len({x.code for x in test if not x.seen}),
    }
    (out / "panel.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    output(out / "scores.csv", results)
    output(out / "classes.csv", quality)
    output(out / "confusion.csv", confusion)
    output(out / "paired.csv", deltas)
    output(
        out / "review.csv",
        [
            {"split": "dev", **review_stats(truth(dev)["tone"], valid[tone], cutoff)},
            {"split": "test", **review_stats(y["tone"], preds[tone], cutoff)},
        ],
    )
    chart(out / "holdout.png", results, confusion)
    print(chosen, metrics(y, selected))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default=".cache")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--title")
    parser.add_argument("--body", default="")
    args = parser.parse_args()
    if args.title is not None and len(tickers(args.title + " " + args.body)) != 1:
        parser.error("Supply one explicit SH/SZ code in the title or body.")
    evaluate(*prepare(load(args.cache)), args.out, args.title, args.body)
