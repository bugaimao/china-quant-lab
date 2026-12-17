"""Twelve-product SHFE screen. Local order intents and receipt reconciliation only."""

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from data_v2 import ALL
from engine import contract_month, prepare
from learn import screened_target
from run_v2 import signal
from soft_model import soft_target

ANCHOR = "2016-01-04"
VERSION = "shfe-screen-1"
GAP = 0.035
# Guard prices, not expected execution prices. No proceeds from exits are assumed.
RESERVE = 1 + GAP
PROFILE = "guarded"
BOOK_KEYS = {
    "book",
    "as_of",
    "equity_cny",
    "available_cny",
    "positions",
    "pending_orders",
    "mode",
    "settlement_confirmed",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(x):
    return json.dumps(
        x, allow_nan=False, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    )


def digest(x):
    return hashlib.sha256(canonical(x).encode("utf-8")).hexdigest()


def unique_keys(pairs):
    out = {}
    for key, val in pairs:
        require(key not in out, f"Duplicate JSON key: {key}")
        out[key] = val
    return out


def load_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_keys
    )


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def validate_book(book, as_of, quotes, execution):
    require(set(book) == BOOK_KEYS, "Unexpected or incomplete account fields")
    require(
        isinstance(book["book"], str) and re.fullmatch("[a-z0-9_]{1,30}", book["book"]),
        "Use an anonymous lowercase book alias",
    )
    require(
        book["as_of"] == as_of and book["settlement_confirmed"] is True,
        "Broker settlement must be confirmed for this as-of date",
    )
    require(book["mode"] in ("run", "hold", "exit"), "Unknown mode")
    require(
        type(book["pending_orders"]) is int and book["pending_orders"] == 0,
        "Reconcile outstanding orders before planning",
    )
    cash, equity = book["available_cny"], book["equity_cny"]
    require(
        number(equity) and equity > 0 and number(cash) and 0 <= cash <= equity,
        "Invalid equity or available funds",
    )
    require(
        type(book["positions"]) is dict, "Positions must map contracts to long lots"
    )
    roots = set()
    for code, lots in book["positions"].items():
        require(code in quotes and code[:2] in ALL, "Unknown holding")
        require(code[:2] not in roots, "Multiple expiries held for one product")
        require(type(lots) is int and lots > 0, "Expected positive integer long lots")
        require(
            contract_month(code) > execution.year * 12 + execution.month,
            "Delivery-month risk: escalate to the broker immediately",
        )
        roots.add(code[:2])


def validate_calendar(days, as_of, execution):
    dates = pd.DatetimeIndex(pd.to_datetime(days, format="%Y-%m-%d", errors="raise"))
    require(
        dates.is_unique and dates.is_monotonic_increasing and not dates.hasnans,
        "Calendar must be sorted and unique",
    )
    require((dates.dayofweek < 5).all(), "Weekend found in SHFE calendar")
    for label in (ANCHOR, as_of, execution):
        require(
            re.fullmatch(r"\d{4}-\d{2}-\d{2}", label) and pd.Timestamp(label) in dates,
            "Missing anchor, as-of or execution trading date",
        )
    i = dates.get_loc(pd.Timestamp(as_of))
    start = dates.get_loc(pd.Timestamp(ANCHOR))
    require(start <= i and i >= 120, "Need the anchor and 121 trading dates")
    require(
        dates.get_loc(pd.Timestamp(execution)) == i + 1,
        "Execution must be the next trading date",
    )
    return dates[i - 120 : i + 1], (i - start) % 5


def panel_window(raw, calendar):
    need = ["date", "code", "prev", "settle", "volume", "oi"]
    require(set(need).issubset(raw), "Missing contract bar fields")
    x = raw[need].copy()
    x["date"] = pd.to_datetime(x.date, format="%Y-%m-%d", errors="raise")
    require(
        not x.date.isna().any() and x.date.max() == calendar[-1],
        "Panel is stale or contains future observations",
    )
    x = x.loc[x.date >= calendar[0]].copy()
    require(
        pd.DatetimeIndex(sorted(x.date.unique())).equals(calendar),
        "Panel/calendar mismatch",
    )
    require(
        x.code.str.fullmatch(r"[a-z]{2}[0-9]{2}(0[1-9]|1[0-2])", na=False).all(),
        "Use normalized SHFE contract codes",
    )
    require(not x.duplicated(["code", "date"]).any(), "Duplicate bar")
    x["root"] = x.code.str[:2]
    require(set(x.root) == set(ALL), "Unexpected commodity universe")
    require(
        x.groupby(["date", "root"]).size().unstack().fillna(0).min().min() >= 2,
        "Incomplete curve history",
    )
    for col in ["prev", "settle", "volume", "oi"]:
        values = pd.to_numeric(x[col], errors="raise")
        require(np.isfinite(values).all(), f"Missing {col}")
        if col in ("volume", "oi"):
            require((values >= 0).all() and (values % 1 == 0).all(), f"Invalid {col}")
        else:
            require((values > 0).all(), f"Invalid {col}")
        x[col] = values
    x = x.sort_values(["date", "code"])
    by_code = x.groupby("code")
    previous = by_code.settle.shift()
    valid = previous.notna()
    require(
        np.allclose(previous[valid], x.prev[valid], rtol=0, atol=1e-6),
        "Settlement chain broken",
    )
    expected_day = x.date.map(dict(zip(calendar[1:], calendar[:-1])))
    require(
        by_code.date.shift()[valid].eq(expected_day[valid]).all(),
        "Contract history has a gap",
    )
    return x


def instrument_rules(table, quotes, as_of, execution):
    fields = {
        "as_of",
        "execution",
        "code",
        "multiplier",
        "margin_rate",
        "max_lots",
        "open_allowed",
    }
    require(set(table) == fields and table.code.is_unique, "Invalid contract master")
    require(
        table.as_of.eq(as_of).all() and table.execution.eq(execution).all(),
        "Stale contract master",
    )
    require(
        set(table.code) == set(quotes), "Contract master does not match as-of panel"
    )
    rules = {}
    for row in table.itertuples(index=False):
        require(row.multiplier == ALL[row.code[:2]], "Contract multiplier changed")
        require(
            number(row.margin_rate) and 0 < row.margin_rate <= 1, "Invalid margin rate"
        )
        require(
            type(row.max_lots) is int and row.max_lots >= 0, "Invalid position limit"
        )
        require(
            type(row.open_allowed) is int and row.open_allowed in (0, 1),
            "Invalid permission",
        )
        rules[row.code] = (row.margin_rate, row.max_lots, bool(row.open_allowed))
    return rules


def desired(m, t, scores, book, filter_low=True, weights_override=None):
    """Research-equivalent target before independent operational controls."""
    row = scores[t]
    weights = (
        weights_override
        if weights_override is not None
        else screened_target(
            row,
            m.returns[t - 59 : t + 1],
            np.ones(len(ALL), dtype=bool),
            filter_low=filter_low,
        )
    )
    require(np.isfinite(weights).all() and (weights >= 0).all(), "Invalid risk weights")
    target = {}
    for j, root in enumerate(ALL):
        code = m.leaders[t, j]
        price = ALL[root] * m.quotes[t][code].settle
        qty = int(weights[j] * book["equity_cny"] / price)
        old = book["positions"].get(code, 0)
        if qty and old and abs(old - qty) * price < 0.02 * book["equity_cny"]:
            qty = old
        if qty:
            target[code] = qty
    return target


def guarded(m, t, requested, rules, book):
    """Clamp inventories and reserve margin before allocating any new risk."""
    equity = book["equity_cny"]
    prior = book["positions"]
    notes = []
    target = {}
    unit = {
        c: m.quotes[t][c].settle * ALL[c[:2]] * RESERVE
        for c in set(prior) | set(requested)
    }
    for code, qty in requested.items():
        margin, limit, permitted = rules[code]
        volumes = [
            m.quotes[d][code].volume / (2 if m.days[d].year < 2020 else 1)
            if code in m.quotes[d]
            else 0
            for d in range(t - 4, t + 1)
        ]
        cap = min(
            limit, int(0.30 * equity / unit[code]), int(0.001 * np.median(volumes))
        )
        if not permitted or m.quotes[t][code].volume <= 0:
            cap = min(cap, prior.get(code, 0))
        if qty > cap:
            notes.append(f"{code}: capped from {qty} to {cap}")
        if cap:
            target[code] = min(cap, qty)
    gross = sum(unit[c] * q for c, q in target.items())
    margin = sum(unit[c] * q * rules[c][0] for c, q in target.items())
    scale = max(1.0, gross / (1.5 * equity), margin / (0.40 * equity))
    if scale > 1:
        notes.append("Gross or margin ceiling reduced all targets")
        target = {c: int(q / scale) for c, q in target.items() if int(q / scale)}

    def reserve(c, quantity):
        return quantity * unit[c] * (rules[c][0] + 0.0008)

    additions = sum(reserve(c, max(q - prior.get(c, 0), 0)) for c, q in target.items())
    exit_cost = sum(
        0.0008 * unit[c] * max(q - target.get(c, 0), 0) for c, q in prior.items()
    )
    if additions + exit_cost > 0.8 * book["available_cny"]:
        notes.append("Insufficient free cash reserve: reductions only")
        target = {c: min(q, prior[c]) for c, q in target.items() if c in prior}
    limits = {
        "stressed_gross": sum(unit[c] * q for c, q in target.items()) / equity,
        "stressed_margin": sum(unit[c] * q * rules[c][0] for c, q in target.items())
        / equity,
    }
    return target, notes, limits


def intents(prior, target, slot, global_close):
    """Generate orders once per contract; never invert a long holding."""
    reductions, openings = [], []
    for code in sorted(set(prior) | set(target)):
        delta = target.get(code, 0) - prior.get(code, 0)
        if not delta:
            continue
        side = "CLOSE_LONG" if delta < 0 else "OPEN_LONG"
        order = {
            "id": f"{slot}-{code}-{side}",
            "code": code,
            "side": side,
            "lots": abs(delta),
            "depends_on": [],
        }
        (reductions if delta < 0 else openings).append(order)
    for order in openings:
        order["depends_on"] = [
            x["id"]
            for x in reductions
            if global_close or x["code"][:2] == order["code"][:2]
        ]
    return reductions + openings


def plan_day(
    m,
    t,
    scores,
    book,
    execution,
    phase,
    rules,
    *,
    research=False,
    filter_low=True,
    weights_override=None,
):
    day = m.days[t].date().isoformat()
    validate_book(book, day, m.quotes[t], pd.Timestamp(execution))
    slot = f"{VERSION}-{book['book']}-{day}"
    prior = book["positions"]
    notes, limits = [], {}
    if book["mode"] == "hold" or (phase != 0 and book["mode"] != "exit"):
        status, target = "HOLD", dict(prior)
    elif book["mode"] == "exit":
        status, target = "EXIT", {}
    elif not research and np.isfinite(scores[t]).sum() < 9:
        status, target = "HOLD", dict(prior)
        notes.append("Insufficient curves for nine longs: manual review required")
    else:
        status = "REBALANCE"
        raw_target = desired(
            m, t, scores, book, filter_low=filter_low, weights_override=weights_override
        )
        target = raw_target
        if not research:
            target, notes, limits = guarded(m, t, target, rules, book)
    if not research and book["mode"] == "run":
        # A missing cross-section or an earlier rejected exit must not leave
        # old contracts unattended into delivery. Retry on off-cycle days.
        near = [c for c in prior if m.quotes[t][c].left == 1 and m.days[t].day >= 15]
        if near and status == "HOLD":
            status = "EXPIRY_EXIT"
            for c in near:
                target.pop(c, None)
                notes.append(f"{c}: mandatory pre-delivery reduction")
        if filter_low and not np.isfinite(scores[t]).all():
            notes.append("Missing scores sorted last, no new lots for these products")
    orders = intents(prior, target, slot, global_close=not research)
    plan = {
        "version": VERSION,
        "slot": slot,
        "profile": "research" if research else PROFILE,
        "as_of": day,
        "execution": execution,
        "phase": int(phase),
        "status": status,
        "account_hash": digest(book),
        "prior": prior,
        "target": target,
        "orders": orders,
        "warnings": notes,
        "limits": limits,
    }
    if status == "REBALANCE":
        row = scores[t]
        ranking = np.argsort(np.where(np.isfinite(row), row, -np.inf), kind="stable")
        plan["screened_out"] = [list(ALL)[j] for j in ranking[:3]] if filter_low else []
        plan["raw_target"] = raw_target
        if weights_override is not None:
            plan["profile"] = "attribution"
            plan.pop("screened_out")
    plan["reference_settle"] = {
        o["code"]: float(m.quotes[t][o["code"]].settle) for o in orders
    }
    plan["plan_hash"] = digest(plan)
    return plan


def make_plan(raw, calendar, book, master, as_of, execution, *, strategy="screen"):
    require(strategy in ("screen", "soft"), "Unknown strategy")
    dates, phase = validate_calendar(calendar, as_of, execution)
    bars = panel_window(raw, dates)
    m = prepare(bars, ALL)
    rules = instrument_rules(master, m.quotes[-1], as_of, execution)
    scores = signal(m.slope)
    soft = strategy == "soft"
    weights = soft_target(scores[-1], m.returns[-60:]) if soft else None
    plan = plan_day(
        m,
        len(m.days) - 1,
        scores,
        book,
        execution,
        phase,
        rules,
        filter_low=not soft,
        weights_override=weights,
    )
    if soft:
        # Retain the same slot for both strategies so a switch cannot double-submit.
        plan["strategy"] = "soft"
        plan["profile"] = PROFILE
        if plan["status"] == "REBALANCE":
            plan["signal_weights"] = {r: float(w) for r, w in zip(ALL, weights)}
        if not np.isfinite(scores[-1]).all():
            plan["warnings"].append(
                "Missing curve scores ranked lowest inside each group"
            )
    plan.pop("plan_hash")
    plan["input_hash"] = digest(
        [
            bars.to_csv(index=False, lineterminator="\n"),
            list(calendar)[: list(calendar).index(execution) + 1],
            rules,
        ]
    )
    plan["plan_hash"] = digest(plan)
    return plan


def freeze(plan, folder):
    """Atomic write-once by book and decision day. Never overwrite an amended snapshot."""
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (plan["slot"] + ".json")
    body = (canonical(plan) + "\n").encode("utf-8")
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
        temp = Path(tmp.name)
        tmp.write(body)
        tmp.flush()
        os.fsync(tmp.fileno())
    try:
        try:
            os.link(temp, path)
        except FileExistsError:
            require(
                path.read_bytes() == body,
                "Conflicting plan already frozen for this book and day",
            )
    finally:
        temp.unlink(missing_ok=True)
    return path


def reconcile(plan, execution, reports):
    """Rebuild the book from an ordered journal of cumulative broker confirmations."""
    require(plan["execution"] == execution, "Expired or premature plan")
    require(
        plan["plan_hash"]
        == digest({k: v for k, v in plan.items() if k != "plan_hash"}),
        "Plan modified",
    )
    orders = {o["id"]: o for o in plan["orders"]}
    progress = {}
    seen = {}
    for r in reports:
        require(
            set(r) == {"event_id", "id", "state", "filled", "execution", "plan_hash"},
            "Bad report fields",
        )
        require(
            r["execution"] == execution and r["plan_hash"] == plan["plan_hash"],
            "Wrong trading day or plan",
        )
        eid = r["event_id"]
        require(type(eid) is str and eid, "Missing broker event ID")
        if eid in seen:
            require(seen[eid] == r, "Conflicting duplicate event")
            continue
        seen[eid] = r
        oid, state, qty = r["id"], r["state"], r["filled"]
        require(oid in orders, "Unknown order")
        order = orders[oid]
        prev_state, last = progress.get(oid, ("WAIT", 0))
        require(
            prev_state not in ("FILLED", "REJECTED", "CANCELLED"),
            "Order already terminal",
        )
        require(
            all(
                progress.get(k, ("WAIT", 0))[0] == "FILLED" for k in order["depends_on"]
            ),
            "Opening reported before required close fills",
        )
        require(
            type(qty) is int and last <= qty <= order["lots"],
            "Invalid cumulative quantity",
        )
        allowed = {
            "ACK": qty == 0,
            "PARTIAL": 0 < qty < order["lots"],
            "FILLED": qty == order["lots"],
            "REJECTED": qty == 0,
            "CANCELLED": qty < order["lots"],
        }
        require(allowed.get(state, False), "Inconsistent report")
        progress[oid] = (state, qty)
    positions = dict(plan["prior"])
    states = {}
    for oid, order in orders.items():
        deps = [states[x] for x in order["depends_on"]]
        if oid in progress:
            state, filled = progress[oid]
            code = order["code"]
            delta = -filled if order["side"] == "CLOSE_LONG" else filled
            positions[code] = positions.get(code, 0) + delta
            require(positions[code] >= 0, "Negative inventory")
        elif any(x in ("REJECTED", "CANCELLED") for x in deps):
            state = "BLOCKED"
        elif not all(x == "FILLED" for x in deps):
            state = "WAIT_CLOSE"
        else:
            state = "UNCONFIRMED"
        states[oid] = state
    positions = {c: q for c, q in positions.items() if q}
    return {
        "plan_hash": plan["plan_hash"],
        "execution": execution,
        "actual_from_reports": positions,
        "states": states,
        "target_met": positions == plan["target"],
        "outstanding": [
            i for i, s in states.items() if s in ("ACK", "PARTIAL", "UNCONFIRMED")
        ],
    }


def preview_open(plan, execution, previous, opening):
    """All-or-none paper fills at reported opens, never an authorization to submit."""
    require(execution == plan["execution"], "Wrong trade date")
    events, filled = [], set()
    for order in plan["orders"]:
        if not set(order["depends_on"]).issubset(filled):
            continue
        c = order["code"]
        ref = previous.get(c)
        require(number(ref) and ref > 0, "Need the immediately preceding settlement")
        if plan["profile"] == PROFILE:
            require(ref == plan["reference_settle"][c], "Stale settlement")
        px = opening.get(c)
        ok = number(px) and px > 0 and abs(px / ref - 1) < GAP
        events.append(
            {
                "id": order["id"],
                "event_id": "paper-" + order["id"],
                "state": "FILLED" if ok else "REJECTED",
                "filled": order["lots"] if ok else 0,
                "execution": execution,
                "plan_hash": plan["plan_hash"],
            }
        )
        if ok:
            filled.add(order["id"])
    return events, reconcile(plan, execution, events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan")
    for name in ["panel", "calendar", "book", "master"]:
        plan.add_argument("--" + name, required=True, type=Path)
    plan.add_argument("--strategy", choices=["screen", "soft"], default="screen")
    plan.add_argument("--as-of", required=True)
    plan.add_argument("--execution", required=True)
    plan.add_argument("--out", type=Path, default=Path(".cache/intents"))
    report = sub.add_parser("reconcile")
    report.add_argument("--plan", type=Path, required=True)
    report.add_argument("--journal", type=Path, required=True)
    report.add_argument("--execution", required=True)
    preview = sub.add_parser("preview")
    preview.add_argument("--plan", type=Path, required=True)
    preview.add_argument("--open", type=Path, required=True)
    opts = parser.parse_args()
    if opts.command == "plan":
        calendar = pd.read_csv(opts.calendar, dtype=str).date.tolist()
        doc = make_plan(
            pd.read_csv(opts.panel),
            calendar,
            load_json(opts.book),
            pd.read_csv(opts.master),
            opts.as_of,
            opts.execution,
            strategy=opts.strategy,
        )
        path = freeze(doc, opts.out)
        print(
            path, doc["status"], len(doc["orders"]), "intents. No orders transmitted."
        )
    elif opts.command == "preview":
        doc, quotes = load_json(opts.plan), load_json(opts.open)
        events, result = preview_open(
            doc, quotes["execution"], doc["reference_settle"], quotes["prices"]
        )
        print(canonical({"journal": events, "simulated": result}))
    else:
        print(
            canonical(
                reconcile(load_json(opts.plan), opts.execution, load_json(opts.journal))
            )
        )


if __name__ == "__main__":
    main()
