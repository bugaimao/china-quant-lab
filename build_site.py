"""Generate the dashboard's offline data bundle from aggregate results only."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BOOK = ROOT / "01-orderbook"


def read(path):
    def convert(k, v):
        if v == "":
            return None
        if k in ("value", "symbol", "date", "window", "bin", "month"):
            return v
        try:
            return float(v)
        except ValueError:
            return v

    with path.open(encoding="utf-8-sig", newline="") as f:
        return [{k: convert(k, v) for k, v in row.items()} for row in csv.DictReader(f)]


def tables(folder, names):
    return {k: read(folder / (k + ".csv")) for k in names}


def guarded():
    folder = ROOT / "02-cta/results_v2"
    months = {}
    for r in read(folder / "guarded_daily.csv"):
        month = r["date"][:7]
        row = months.setdefault(month, {"date": month, "guarded": 0.0, "long": 0.0})
        for field, key in (("guarded", "screen"), ("long", "long")):
            row[field] = (1 + row[field]) * (1 + r[key]) - 1
    stats = []
    for r in read(folder / "guarded_paired.csv"):
        if r["block"] != 20:
            continue
        for field, key in (("guarded", "screen"), ("long", "long")):
            stats.append(
                dict(
                    strategy=field,
                    window=r["window"],
                    cumulative=r[key + "_return"],
                    cagr=r[key + "_cagr"],
                    max_dd=r[key + "_max_dd"],
                    sharpe=r[key + "_sharpe"],
                    beta=r["beta"],
                )
            )
    return dict(monthly=list(months.values()), metrics=stats)


def bundle():
    return dict(
        execution={
            k: tables(BOOK / "execution_results" / k, ["metrics", "groups"])
            for k in ("replication", "pilot", "hurdle")
        },
        book=tables(BOOK / "results_v2", ["summary", "month", "bins", "stocks"]),
        overlay=read(BOOK / "overlay/results/overlay.csv"),
        guarded=guarded(),
        cta=tables(
            ROOT / "02-cta/results_v2",
            ["monthly", "metrics", "learn_metrics", "learn_monthly"],
        ),
        news=read(ROOT / "03-news/results/triage.csv"),
        risk=read(ROOT / "04-volatility/results/alerts.csv"),
    )


def generate():
    data = json.dumps(
        bundle(), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    return "const D=" + data + ";\n"


if __name__ == "__main__":
    (ROOT / "docs/data.js").write_bytes(generate().encode("utf-8"))
