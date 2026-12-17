"""SZ 500-share execution timing, one existing order and two observed books."""

import argparse
import hashlib
import json
import math
import re
import sqlite3
import struct
from datetime import datetime, timedelta, timezone
from pathlib import Path

TZ = timezone(timedelta(hours=8))
FEATURES = [
    "pressure",
    "step",
    "change",
    "spread",
    "depth",
    "opposite",
    "log_price",
    "minute",
    "pressure3",
    "pressure10",
    "sweep",
    "shape",
    "outer_change",
    "width_bp",
    "participation",
]
LOTS = 500


def validate(condition, reason):
    if not condition:
        raise ValueError(reason)


def stamp(s):
    dt = datetime.fromisoformat(s)
    validate(dt.utcoffset() == timedelta(hours=8), "need explicit UTC+08:00")
    return dt


def load_model(path, expected):
    raw = path.read_bytes()
    validate(hashlib.sha256(raw).hexdigest() == expected, "model checksum")
    model = json.loads(raw)
    validate(
        model["version"] == "sz500-v1"
        and model["features"] == FEATURES
        and model["cutoff"] == "2023-06-30"
        and len(model["trees"]) == 100,
        "model contract",
    )
    for tree in model["trees"]:
        validate(1 <= len(tree) <= 23, "tree length")
        for i, node in enumerate(tree):
            if len(node) == 1:
                validate(math.isfinite(node[0]), "leaf value")
            else:
                f, threshold, left, right, missing_left = node
                validate(
                    type(f) is int
                    and 0 <= f < len(FEATURES)
                    and math.isfinite(threshold)
                    and type(left) is type(right) is int
                    and type(missing_left) is bool
                    and i < left < len(tree)
                    and i < right < len(tree),
                    "bad tree",
                )
    return model


def score(model, x):
    total = model["base"]
    for tree in model["trees"]:
        node = tree[0]
        while len(node) > 1:
            f, threshold, left, right, missing_left = node
            val = x[f]
            go_left = missing_left if math.isnan(val) else val <= threshold
            node = tree[left if go_left else right]
        total += node[0]
    validate(math.isfinite(total), "nonfinite prediction")
    return total


def book(row, symbol, when):
    validate(
        row["symbol"] == symbol and stamp(row["at"]) == when, "symbol or grid mismatch"
    )
    validate(
        0 <= (when - stamp(row["event"])).total_seconds() <= 15
        and row["stale"] is False,
        "stale or future quote",
    )
    bid, ask = row["bid"], row["ask"]
    for levels, sign in ((bid, -1), (ask, 1)):
        validate(1 <= len(levels) <= 10, "invalid book depth")
        prev = None
        for price, size in levels:
            validate(
                type(price) is int
                and type(size) is int
                and 0 < price < 100000000
                and 0 < size < 10**12,
                "prices in fen and sizes in shares required",
            )
            validate(prev is None or sign * (price - prev) > 0, "unordered depth")
            prev = price
    validate(bid[0][0] < ask[0][0], "crossed quote")
    return bid, ask


def features(previous, current, side, minute):
    def mid(b):
        return (b[0][0][0] / 100 + b[1][0][0] / 100) / 2

    def pressure(b, k):
        buy, sell = (sum(v for _, v in a[:k]) for a in b)
        return side * (buy - sell) / (buy + sell)

    bid, ask = current
    m = mid(current)
    spread = ask[0][0] - bid[0][0]
    other = ask if side == 1 else bid
    volume = other[0][1]
    amount = 0.0
    needed = LOTS
    for price, size in other:
        use = min(needed, size)
        amount += price / 100 * use
        needed -= use
    sweep = math.nan if needed else side * (amount / LOTS - other[0][0] / 100) * 1e4 / m
    values = (
        pressure(current, 1),
        side * (m / mid(previous) - 1) * 1e4,
        pressure(current, 1) - pressure(previous, 1),
        spread,
        math.log1p(bid[0][1] + ask[0][1]),
        math.log1p(volume),
        math.log(m),
        minute,
        pressure(current, 3),
        pressure(current, 10),
        sweep,
        volume / sum(v for _, v in other),
        pressure(current, 10) - pressure(previous, 10),
        spread * 100 / m,
        LOTS / math.expm1(math.log1p(volume)),
    )

    stable = [
        0.0 if k in ("step", "sweep") and abs(v) < 1e-8 else v
        for k, v in zip(FEATURES, values, strict=True)
    ]
    return struct.unpack("<15f", struct.pack("<15f", *stable))


def combine(fast, slow, mid, rule):
    validate(rule in ("average", "joint", "tick"), "dual clock rule")
    validate(
        math.isfinite(fast) and math.isfinite(slow) and mid > 0, "invalid forecast"
    )
    prediction = (fast + slow) / 2 if rule == "average" else min(fast, slow)
    return prediction, 1.0 + (10 / mid if rule == "tick" else 0.0)


def decide(model, request, now):
    symbol = request["symbol"]
    validate(re.fullmatch(r"(00|30)[0-9]{4}\.SZ", symbol), "out-of-scope security")
    validate(
        re.fullmatch(r"[A-Za-z0-9._-]{1,80}", request["parent_id"]), "invalid parent ID"
    )
    validate(
        request["side"] in ("BUY", "SELL")
        and type(request["shares"]) is int
        and request["shares"] == LOTS,
        "size or side",
    )
    side = 1 if request["side"] == "BUY" else -1
    if side < 0:
        validate(
            type(request["sellable"]) is int and request["sellable"] >= LOTS,
            "insufficient sellable inventory",
        )
    dt = stamp(request["current"]["at"])
    minute = dt.hour * 60 + dt.minute
    validate(
        now.tzinfo is not None and 0 <= (now - dt).total_seconds() < 15,
        "late or future request",
    )
    validate(
        dt.date().isoformat() > model["cutoff"]
        and dt.weekday() < 5
        and dt.second == dt.microsecond == 0
        and minute % 5 == 0
        and (575 <= minute <= 685 or 785 <= minute <= 890),
        "outside evaluation grid",
    )
    validate(
        request["session_open"] is True and request["risk_approved"] is True,
        "risk approval required",
    )
    last = book(request["previous"], symbol, dt - timedelta(seconds=15))
    current = book(request["current"], symbol, dt)
    x = features(last, current, side, minute)
    saving = score(model, x)
    extra = {}
    hurdle = 1.0
    if "secondary" in model:
        alt = score(model["secondary"], x)
        rule = model["rule"]
        extra = {"rule": rule, "fast_bp": saving, "slow_bp": alt}
        mid = (current[0][0][0] + current[1][0][0]) / 200
        saving, hurdle = combine(saving, alt, mid, rule)
        extra["hurdle_bp"] = hurdle
    delay = 60 if saving > hurdle else 15
    return {
        "parent_id": request["parent_id"],
        "symbol": symbol,
        "side": request["side"],
        "shares": LOTS,
        "bid_fen": current[0][0][0],
        "ask_fen": current[1][0][0],
        "model": model["version"],
        **extra,
        "predicted_saving_bp": saving,
        "delay_seconds": delay,
        "earliest": (dt + timedelta(seconds=delay)).isoformat(),
        "expires": (dt + timedelta(seconds=120)).isoformat(),
    }


def register(db, model, digest, request, now):
    """One immutable timing decision per upstream order, with no order transmission."""
    decision = decide(model, request, now)
    key = request["parent_id"]
    fingerprint = hashlib.sha256(
        json.dumps(request, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    with db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS timings(id TEXT PRIMARY KEY, payload TEXT, model TEXT, decision TEXT)"
        )
        cursor = db.execute(
            "INSERT OR IGNORE INTO timings VALUES(?,?,?,?)",
            (key, fingerprint, digest, json.dumps(decision)),
        )
        saved = db.execute(
            "SELECT payload,model,decision FROM timings WHERE id=?", (key,)
        ).fetchone()
        validate(saved[:2] == (fingerprint, digest), "parent ID conflict")
    return {**json.loads(saved[2]), "new_decision": cursor.rowcount == 1}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("request", type=Path)
    p.add_argument("--model", type=Path, default=Path("data/sz500.json"))
    p.add_argument("--sha256", required=True)
    p.add_argument(
        "--rule", choices=("original", "average", "joint", "tick"), default="original"
    )
    p.add_argument("--slow-model", type=Path)
    p.add_argument("--slow-sha256")
    p.add_argument(
        "--replay-at", help="explicit simulation clock, never journals a decision"
    )
    p.add_argument("--journal", type=Path, default=Path("data/decisions.sqlite"))
    a = p.parse_args()
    try:
        model = load_model(a.model, a.sha256)
        digest = a.sha256
        validate(
            model.get("clock", "fast") == "fast" and "secondary" not in model,
            "primary clock required",
        )
        if a.rule != "original":
            validate(
                model.get("clock") == "fast" and a.slow_model and a.slow_sha256,
                "two signed-off clock files required",
            )
            slow = load_model(a.slow_model, a.slow_sha256)
            validate(
                slow.get("clock") == "slow" and "secondary" not in slow,
                "secondary clock required",
            )
            model = {**model, "secondary": slow, "rule": a.rule}
            digest = hashlib.sha256(
                (a.sha256 + a.slow_sha256 + a.rule).encode()
            ).hexdigest()
        else:
            validate(
                a.slow_model is None and a.slow_sha256 is None,
                "unexpected secondary clock",
            )
        req = json.loads(a.request.read_bytes())
        if a.replay_at:
            decision = decide(model, req, stamp(a.replay_at))
            decision["mode"] = "replay"
        else:
            db = sqlite3.connect(a.journal)
            try:
                decision = register(db, model, digest, req, datetime.now(TZ))
            finally:
                db.close()
            decision["mode"] = "timing_only"
        if not a.replay_at:
            validate(
                datetime.now(TZ) < stamp(decision["earliest"]), "decision clock expired"
            )
        print(json.dumps(decision, allow_nan=False))
    except (
        OSError,
        KeyError,
        ValueError,
        IndexError,
        TypeError,
        OverflowError,
        sqlite3.Error,
    ) as exc:
        print(json.dumps({"status": "HALT", "reason": str(exc)}))
        raise SystemExit(2)


if __name__ == "__main__":
    main()
