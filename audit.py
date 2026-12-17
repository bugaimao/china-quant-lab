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


def applications():
    from build_site import generate, read
    from collections import Counter

    assert (ROOT / "docs/data.js").read_text(encoding="utf-8") == generate()
    for r in table("03-news", "triage"):
        n, errors, reviewed, caught = (
            int(r[k]) for k in ("n", "errors", "reviewed", "caught")
        )
        assert 0 <= caught <= reviewed <= n
        assert caught <= errors <= n
        if reviewed:
            close(caught / reviewed, r["precision"])
        if errors:
            close(caught / errors, r["coverage"])
        if n > reviewed:
            close(1 - (errors - caught) / (n - reviewed), r["auto_accuracy"])
    alerts = table("04-volatility", "alerts")
    for r in alerts:
        assert int(r["dates"]) * 4 == int(r["alerts"])
        close(int(r["hits"]) / int(r["alerts"]), r["precision"])
        close(int(r["hits"]) / int(r["events"]), r["recall"])
        if r["window"] == "all":
            rows = [
                x for x in alerts if x["model"] == r["model"] and x["window"] != "all"
            ]
            for key in ("hits", "alerts", "events", "observations"):
                assert sum(int(x[key]) for x in rows) == int(r[key])
    placebo = read(ROOT / "02-cta/results_v2/placebo.csv")
    assert len(placebo) == 3 * 399
    for period in ("forward", "extension", "combined"):
        block = [r for r in placebo if r["window"] == period]
        assert Counter(r["family"] for r in block) == {
            "actual": 1,
            "sector": 199,
            "all": 199,
        }
        assert len({r["run"] for r in block}) == 399
    stress = read(ROOT / "02-cta/results_v2/entry_stress.csv")
    assert len(stress) == 18 and {
        (r["clock"], r["window"], r["fee_bp"]) for r in stress
    } == {
        (clock, period, fee)
        for clock in ("open", "close")
        for period in ("forward", "extension", "combined")
        for fee in (2, 5, 10)
    }
    for row in stress:
        for key in ("screen_shifted", "long_shifted"):
            assert (row[key] > 0) == (row["clock"] == "close")
        if row["clock"] == "open" and row["fee_bp"] == 2:
            ref = next(
                r
                for r in read(ROOT / "02-cta/results_v2/guarded_paired.csv")
                if r["window"] == row["window"] and r["block"] == 20
            )
            for key in ref:
                if key != "window":
                    close(row[key], ref[key])
    for name in ("parity", "online_check"):
        checks = read(ROOT / f"01-orderbook/execution_results/{name}.csv")
        assert checks and all(
            r["stocks"] == 232 and r["decision_errors"] == 0 for r in checks
        )
        assert sum(r.get("orders", r.get("rows")) for r in checks) >= 11000
        assert all(
            r.get("max_score_diff", r.get("max_abs_error")) <= 1e-9 for r in checks
        )


def research():
    from build_site import read

    clocks = read(ROOT / "01-orderbook/results_v3/metrics.csv")
    assert len(clocks) == 5
    for r in clocks:
        close(r["mix"], (r["fast"] + r["slow"]) / 2)
        close(r["shock"], r["mix"] - r["tick_cost"])
        close(r["wait"], r["waits"] / r["orders"])
    soft = read(ROOT / "02-cta/results_v3/soft_replay.csv")
    assert sum(r["decision"] for r in soft) == 530
    assert all(
        r["weight_lot_order_mismatches"] == 0 and r["max_return_diff"] < 1e-12
        for r in soft
    )
    qs = read(ROOT / "03-news/results/quarters.csv")
    queue = read(ROOT / "03-news/results/rolling.csv")
    for method in ("margin", "carry", "views", "random"):
        for mode in ("reference", "text"):
            for cap in (1, 2, 5):
                rows = [
                    r
                    for r in queue
                    if r["dedup"] == mode and r["cap"] == cap and r["method"] == method
                ]
                allrow = next(r for r in rows if r["sample"] == "all")
                for k in ("n", "days", "errors"):
                    close(allrow[k], sum(r[k] for r in qs if r["dedup"] == mode))
                for k in ("reviewed", "caught", "errors"):
                    close(
                        allrow[k],
                        sum(
                            r[k]
                            for r in rows
                            if str(r["sample"]).split(".")[0] in ("2022", "2023")
                        ),
                    )
                close(allrow["minutes"], allrow["reviewed"] * 3)
                close(allrow["coverage"], allrow["caught"] / allrow["errors"])
    budget = read(ROOT / "04-volatility/results_v3/budget.csv")
    for r in budget:
        assert r["hits"] == r["fixed_hits"] - r["lost"] + r["added"]
        assert r["used"] == r["fixed_slots"] - r["saved"] + r["redeemed"]
        close(r["precision"], r["hits"] / r["used"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    for check in (orderbook, cta, news, volatility, applications, research):
        check()
        print("OK", check.__name__)
