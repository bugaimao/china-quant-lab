"""Cross-check the published tables without any model packages or source data."""

import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def table(project, name):
    path = ROOT / project / "results" / (name + ".csv")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows, path
    return rows


def close(a, b, tol=1e-7):
    assert math.isclose(float(a), float(b), abs_tol=tol), (a, b)


def orderbook():
    project = "01-orderbook"
    splits = {r["split"]: r for r in table(project, "sample")}
    assert splits["fit"]["last"] < splits["validation"]["first"]
    assert splits["validation"]["last"] < splits["test"]["first"]
    assert splits["validation"]["last"] < splits["transfer"]["first"]
    for r in splits.values():
        close(r["n"], sum(int(r[key]) for key in ("down", "flat", "up")))
    for r in table(project, "metrics"):
        close(r["n"], splits[r["split"]]["n"])
    for r in table(project, "costs"):
        close(r["coverage"], int(r["signals"]) / int(splits[r["split"]]["n"]))
        close(float(r["same_grid_bp"]) - float(r["cross_bp"]), r["after_cross_bp"])
        assert 0 < int(r["delayed_n"]) <= int(r["signals"])


def cta():
    project = "02-cta"
    monthly = table(project, "monthly")
    assert len(monthly) == 120
    for r in table(project, "metrics"):
        if r["window"] not in {"forward", "all"}:
            continue
        years = 7 if r["window"] == "forward" else 10
        growth = math.prod(1 + float(m[r["scenario"]]) for m in monthly[-12 * years :])
        close(growth ** (1 / years) - 1, r["cagr"], tol=1e-6)


def news():
    project = "03-news"
    (test,) = (
        r
        for r in table(project, "scores")
        if r["split"] == "test" and r["model"] == "selected"
    )
    for task in ("event", "tone"):
        rows = [r for r in table(project, "confusion") if r["task"] == task]
        close(sum(int(r["n"]) for r in rows), test["n"])
        scores = []
        for label in sorted({r["actual"] for r in rows}):
            tp = sum(
                int(r["n"]) for r in rows if r["actual"] == r["predicted"] == label
            )
            denom = sum(
                int(r["n"]) * ((r["actual"] == label) + (r["predicted"] == label))
                for r in rows
            )
            scores.append(2 * tp / denom)
        close(sum(scores) / len(scores), test[task + "_macro_f1"])


def volatility():
    project = "04-volatility"
    annual = table(project, "year")
    for r in table(project, "metrics"):
        rows = [i for i in annual if i["model"] == r["model"]]
        assert sorted(int(i["year"]) for i in rows) == list(range(2020, 2026))
        close(sum(float(i["n"]) for i in rows), r["n"])
        close(
            sum(float(i["n"]) * float(i["qlike"]) for i in rows) / float(r["n"]),
            r["qlike"],
        )
        total = sum(
            (float(i["n"]) - float(i["excluded_pct"])) * float(i["rmspe"]) ** 2
            for i in rows
        )
        close(math.sqrt(total / (float(r["n"]) - float(r["excluded_pct"]))), r["rmspe"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    for check in (orderbook, cta, news, volatility):
        check()
        print("OK", check.__name__)
