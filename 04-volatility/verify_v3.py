"""Reconcile model and budget counts using published aggregates, no raw files required."""

import argparse
import csv
import math
from pathlib import Path


def check(folder):
    def read(name):
        with (folder / (name + ".csv")).open(encoding="utf8", newline="") as f:
            return list(csv.DictReader(f))

    def equal(x, y):
        if not math.isclose(float(x), float(y), abs_tol=2e-8):
            raise ValueError((x, y))

    summary = read("summary")
    yearly = read("year")
    prob = read("probability")
    budget = read("budget")
    for period in read("folds"):
        if not period["last_train"] < period["first_test"] <= period["last_test"]:
            raise ValueError("Invalid time order")
    for r in summary:
        equal(r["alerts"], 4 * int(r["days"]))
        equal(r["precision"], int(r["hits"]) / int(r["alerts"]))
        equal(r["recall"], int(r["hits"]) / int(r["events"]))
        equal(r["capacity_recall"], int(r["hits"]) / int(r["capacity"]))
        if r["window"] == "full":
            for table in [yearly, read("regime"), read("stock")]:
                for field in ["alerts", "n", "hits", "events", "misses"]:
                    equal(
                        r[field],
                        sum(int(a[field]) for a in table if a["model"] == r["model"]),
                    )
    for r in budget:
        equal(
            int(r["saved"]) - int(r["redeemed"]), int(r["fixed_slots"]) - int(r["used"])
        )
        equal(int(r["added"]) - int(r["lost"]), int(r["gain"]))
        equal(int(r["hits"]) - int(r["fixed_hits"]), int(r["gain"]))
        if int(r["peak"]) > 8 or int(r["used"]) > int(r["fixed_slots"]):
            raise ValueError("Budget violation")
        if len(r["window"]) == 4 and r["window"].isdigit():
            (base,) = (
                b
                for b in yearly
                if b["year"] == r["window"] and b["model"] == r["model"]
            )
            equal(r["fixed_hits"], base["hits"])
        if r["window"] == "full":
            for key in [
                "hits",
                "added",
                "lost",
                "saved",
                "redeemed",
                "used",
                "fixed_hits",
                "fixed_slots",
            ]:
                equal(
                    r[key],
                    sum(
                        int(a[key])
                        for a in budget
                        if a["window"].isdigit()
                        and a["model"] == r["model"]
                        and a["cap"] == r["cap"]
                    ),
                )
    for window in ["full", "2020-2025", "2026"]:
        (direct,) = (
            r for r in prob if r["model"] == "Direct" and r["window"] == window
        )
        (base,) = (
            r for r in summary if r["model"] == "Direct" and r["window"] == window
        )
        for r in read("recalibration"):
            if r["window"] == window:
                equal(r["hits"], base["hits"])
                if r["method"] == "probability":
                    equal(r["brier"], direct["brier"])
    print("Verified folds, alerts, budgets and calibrated scores.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results_v3"))
    check(p.parse_args().out)
