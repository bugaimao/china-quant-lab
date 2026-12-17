"""Post-trade cost per 500-share parent, matched to a saved timing decision."""

import argparse
import json
import sqlite3
from datetime import timedelta
from pathlib import Path

from execution_policy import LOTS, stamp, validate


def calculate(decision, report):
    """All-in realized cost in bp. Exposure of any missing shares stays explicit."""
    for key in ("parent_id", "symbol", "side", "shares", "bid_fen", "ask_fen"):
        validate(decision[key] == report[key], "parent mismatch")
    validate(type(report["shares"]) is int and report["shares"] == LOTS, "size")
    validate(report["side"] in ("BUY", "SELL"), "side")
    sign = 1 if report["side"] == "BUY" else -1
    first = stamp(decision["earliest"])
    end = stamp(decision["expires"])
    validate(stamp(report["asof"]) >= end, "incomplete reporting window")
    arrival = first - timedelta(seconds=decision["delay_seconds"])
    validate(end == arrival + timedelta(seconds=120), "clock mismatch")
    validate(stamp(report["arrival"]) == arrival, "arrival mismatch")
    bid, ask = report["bid_fen"], report["ask_fen"]
    validate(type(bid) is type(ask) is int and 0 < bid < ask, "invalid arrival")
    fees = report["fees_fen"]
    validate(type(fees) is int and fees >= 0, "total parent fees required")
    mid2 = bid + ask
    qty = cash = late = premature = 0
    seen = set()
    for fill in report["fills"]:
        key = fill["fill_id"]
        validate(
            isinstance(key, str) and key and key not in seen,
            "invalid or duplicate fill",
        )
        seen.add(key)
        ts = stamp(fill["at"])
        validate(arrival <= ts <= stamp(report["asof"]), "fill clock")
        q, price = fill["qty"], fill["price_fen"]
        validate(type(q) is type(price) is int and q > 0 and price > 0, "fill units")
        qty += q
        validate(qty <= LOTS, "overfill")
        cash += q * price
        late += q * (ts > end)
        premature += q * (ts < first)
    valid = qty == LOTS and not late and not premature
    cost = 10000 * (sign * (2 * cash - mid2 * qty) + 2 * fees) / (mid2 * LOTS)
    baseline = report.get("early_total_fen")
    validate(baseline is None or type(baseline) is int and baseline > 0, "benchmark")
    # For BUY the reference includes fees. For SELL it is net proceeds.
    diff = None
    if valid and baseline is not None:
        diff = 20000 * (sign * (baseline - cash) - fees) / (mid2 * LOTS)
    return {
        "parent_id": decision["parent_id"],
        "filled": qty,
        "remaining": LOTS - qty,
        "late_shares": late,
        "premature_shares": premature,
        "filled_vwap_fen": cash / qty if qty else None,
        "full_cost_bp": cost if valid else None,
        "saving_vs_quoted_early_bp": diff,
        "status": "OK" if valid else "REVIEW",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--journal", type=Path)
    source.add_argument("--replay", type=Path)
    args = p.parse_args()
    try:
        report = json.loads(args.report.read_bytes())
        if args.journal:
            db = sqlite3.connect(args.journal.resolve().as_uri() + "?mode=ro", uri=True)
            try:
                row = db.execute(
                    "SELECT decision FROM timings WHERE id=?", (report["parent_id"],)
                ).fetchone()
                validate(row is not None, "unknown parent")
                decision = json.loads(row[0])
            finally:
                db.close()
        else:
            decision = json.loads(args.replay.read_text(encoding="utf-8-sig"))
            validate(decision["mode"] == "replay", "replay decision required")
        result = calculate(decision, report)
        result["mode"] = "replay" if args.replay else "journal"
        print(json.dumps(result, allow_nan=False))
        if result["status"] != "OK":
            raise SystemExit(3)
    except (
        ValueError,
        KeyError,
        TypeError,
        OverflowError,
        sqlite3.Error,
        OSError,
    ) as e:
        print(json.dumps({"status": "HALT", "reason": str(e)}))
        raise SystemExit(2)


if __name__ == "__main__":
    main()
