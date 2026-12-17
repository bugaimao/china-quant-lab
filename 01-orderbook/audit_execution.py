"""Offline reconciliation of decision counts, costs, coverage and execution savings."""

import csv
import math
from pathlib import Path

ROOT = Path(__file__).parent / "execution_results"


def read(group, file):
    with (ROOT / group / (file + ".csv")).open(encoding="utf8") as src:
        return list(csv.DictReader(src))


def check():
    for name, count in [
        ("diagnostic", 6),
        ("pilot", 47),
        ("replication", 236),
        ("hurdle", 236),
    ]:
        scores = {v["model"]: v for v in read(name, "metrics")}
        main = scores["hurdle" if name == "hurdle" else "full"]
        parts = read(name, "groups")
        n = int(main["orders"])
        if name != "hurdle":
            coverage = read(name, "coverage")
            assert (
                len(coverage) == count
                and sum(int(r["eval_slots"]) for r in coverage) * 2 == n
            )
        for row in scores.values():
            assert (
                int(row["orders"]) == n
                and int(row["correct_n"])
                <= int(row["changed_n"])
                <= int(row["paired_n"])
                <= n
            )
            assert math.isclose(
                float(row["saved"]),
                float(row["early_cost"]) - float(row["cost"]),
                abs_tol=1e-8,
            )
        for group in set(r["group"] for r in parts):
            block = [r for r in parts if r["group"] == group]
            for key in ("orders", "failed_n", "correct_n", "changed_n"):
                assert sum(int(r[key]) for r in block) == int(main[key])
            for add, stress in [(0, main["model"]), (0.5, "slip05"), (1, "slip1")]:
                mean = (
                    sum(
                        int(r["orders"])
                        * (float(r["saved"]) - add * float(r["wait_filled"]))
                        for r in block
                    )
                    / n
                )
                assert math.isclose(mean, float(scores[stress]["saved"]), abs_tol=1e-8)
        print(name, n, "OK")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    check()
