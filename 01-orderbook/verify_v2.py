"""Check the published extension from aggregates alone, without PyTorch or raw files."""

import argparse
import csv
import math
from pathlib import Path


def verify_results(out):
    def read(name):
        with (out / f"{name}.csv").open(encoding="utf8", newline="") as f:
            return list(csv.DictReader(f))

    def equal(x, y):
        if not math.isclose(float(x), float(y), abs_tol=2e-8):
            raise ValueError((x, y))

    summary = read("summary")
    counts = read("confusion")
    bins = read("bins")
    stocks = read("stocks")
    month = read("month")
    labels = read("label_audit")
    coverage = read("coverage")
    ci = read("intervals")
    if len({r["symbol"] for r in labels}) != len(labels):
        raise ValueError("Overlapping symbols")
    equal(len(summary), 4 * len({r["sample"] for r in summary}))
    for sample, total in [("systematic", 47), ("replication", 236)]:
        group = [r for r in summary if r["sample"] == sample]
        if not group and sample == "replication":
            continue
        label = {r["symbol"]: r for r in labels if r["sample"] == sample}
        equal(len(label), total)
        cov = [r for r in coverage if r["sample"] == sample]
        equal(len(cov), total)
        for r in cov:
            equal(r["test_n"], label[r["symbol"]]["n"])
        intervals = {
            r["metric"]: float(r["estimate"]) for r in ci if r["sample"] == sample
        }

        def selected(table, model, sample=sample):
            return [r for r in table if r["sample"] == sample and r["model"] == model]

        for row in group:
            model = row["model"]
            (c,) = selected(counts, model)
            n = int(row["n"])
            actual = [sum(int(c[f"c{i}{j}"]) for j in range(3)) for i in range(3)]
            equal(sum(actual), n)
            equal(actual[1] / n, row["flat_accuracy"])
            for i, key in enumerate(["down", "flat", "up"]):
                equal(actual[i], sum(int(r[key]) for r in label.values()))
            true = [int(c[f"c{i}{i}"]) for i in range(3)]
            equal(sum(true) / n, row["accuracy"])
            equal(
                sum(true[i] / actual[i] for i in range(3)) / 3, row["balanced_accuracy"]
            )
            for frame in (stocks, month):
                parts = selected(frame, model)
                for field in ["n", "signals", "pairs", "moving_n", "signal_moving_n"]:
                    equal(row[field], sum(int(r[field]) for r in parts))
                for field, weight in [
                    ("loss", "n"),
                    ("accuracy", "n"),
                    ("net_bp", "signals"),
                    ("signal_hit", "signals"),
                    ("later_net_bp", "pairs"),
                    ("moving_hit", "moving_n"),
                ]:
                    den = int(row[weight])
                    if den:
                        equal(
                            row[field],
                            sum(
                                float(r[field]) * int(r[weight])
                                for r in parts
                                if int(r[weight])
                            )
                            / den,
                        )
            if model == "Prior":
                equal(row["accuracy"], row["flat_accuracy"])
                continue
            levels = selected(bins, model)
            equal(len(levels), 6)
            equal(sum(int(r["n"]) for r in levels), n)
            equal(
                sum(
                    int(r["n"])
                    for r in levels
                    if r["bin"] in ("90-95", "95-99", "99-100")
                ),
                row["signals"],
            )
            equal(float(row["gross_bp"]) - float(row["cross_bp"]), row["net_bp"])
            equal(int(row["signals"]) / n, row["coverage"])
            equal(
                int(row["signals"]) * float(row["signal_hit"]) / n,
                int(row["signal_moving_n"]) * float(row["signal_moving_hit"]) / n,
            )
            if model == "BookNet":
                for metric in ("net_bp", "later_net_bp", "moving_hit", "signal_hit"):
                    equal(intervals[metric], row[metric])
                equal(
                    intervals["accuracy_vs_flat"],
                    float(row["accuracy"]) - float(row["flat_accuracy"]),
                )
                for name in ("Tree-L1", "Imbalance", "Prior"):
                    equal(
                        intervals[f"loss_vs_{name}"],
                        float(row["loss"]) - float(selected(summary, name)[0]["loss"]),
                    )
        print("Reconciled", sample, total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results_v2"))
    verify_results(parser.parse_args().out)
