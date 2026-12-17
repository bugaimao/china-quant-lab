"""Write a fully artificial book, trading calendar, prices and roll-failure example."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data_v2 import ALL
from screen_orders import ANCHOR, canonical, make_plan, preview_open


def synthetic():
    # These are synthetic weekdays, not an exchange holiday calendar.
    days = pd.bdate_range(end=ANCHOR, periods=121)
    execution = "2016-01-05"
    calendar = list(days.strftime("%Y-%m-%d")) + [execution]
    rows, master = [], []
    for j, (root, mult) in enumerate(ALL.items()):
        level = 100000 / mult
        for expiry, oi, spread in [
            ("1604", 1000, 0.99),
            ("1605", 90000, 1.0),
            ("1609", 40000, 1.038 - 0.007 * j),
        ]:
            code = root + expiry
            prev = level * spread
            for i, day in enumerate(days):
                price = round(
                    level * spread * (1 + 0.016 * np.sin(0.3 * i + 0.5 * j)), 6
                )
                rows.append([day.date().isoformat(), code, prev, price, 100000, oi])
                prev = price
            master.append([ANCHOR, execution, code, mult, 0.20, 500, 1])
    bars = pd.DataFrame(
        rows, columns=["date", "code", "prev", "settle", "volume", "oi"]
    )
    reference = pd.DataFrame(
        master,
        columns=[
            "as_of",
            "execution",
            "code",
            "multiplier",
            "margin_rate",
            "max_lots",
            "open_allowed",
        ],
    )
    book = {
        "book": "fiction",
        "as_of": ANCHOR,
        "equity_cny": 20000000,
        "available_cny": 16000000,
        "positions": {"ag1605": 8, "bu1604": 12},
        "pending_orders": 0,
        "mode": "run",
        "settlement_confirmed": True,
    }
    return bars, calendar, book, reference


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--strategy", choices=["screen", "soft"], default="screen")
    args = p.parse_args()
    alias = "fiction_soft" if args.strategy == "soft" else "fiction"
    folder = args.out or Path(".cache") / alias
    folder.mkdir(parents=True, exist_ok=True)
    bars, days, book, master = synthetic()
    book["book"] = alias
    bars.to_csv(folder / "bars.csv", index=False)
    pd.DataFrame({"date": days}).to_csv(folder / "calendar.csv", index=False)
    master.to_csv(folder / "master.csv", index=False)
    (folder / "book.json").write_text(canonical(book), encoding="utf-8")
    plan = make_plan(
        pd.read_csv(folder / "bars.csv"),
        days,
        book,
        pd.read_csv(folder / "master.csv"),
        ANCHOR,
        days[-1],
        strategy=args.strategy,
    )
    prices = dict(plan["reference_settle"])
    for tag in ("filled", "rejected"):
        if tag == "rejected":
            prices["bu1604"] *= 1.05
        quotes = {"execution": days[-1], "prices": prices}
        events, _ = preview_open(plan, days[-1], plan["reference_settle"], prices)
        (folder / (tag + "_open.json")).write_text(canonical(quotes), encoding="utf-8")
        (folder / (tag + "_events.json")).write_text(
            canonical(events), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
