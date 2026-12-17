"""Independent opening-order replay. Publish counts and aggregate returns only."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data_v2 import ALL
from engine import CAPITAL, prepare, simulate
from learn import screened_target
from run_v2 import signal
from screen_orders import ANCHOR, make_plan, plan_day, preview_open
from shfe_data import check


def check_snapshot(panel, m, t, book, calendar, expected, soft_weights=None):
    d, execution = calendar[t], calendar[t + 1]
    master = pd.DataFrame(
        [
            {
                "code": c,
                "as_of": d,
                "execution": execution,
                "multiplier": ALL[c[:2]],
                "open_allowed": 1,
                "max_lots": 10000,
                "margin_rate": 0.20,
            }
            for c in m.quotes[t]
        ]
    )
    raw = panel.loc[m.days[t - 120] : m.days[t]].reset_index()
    plan = make_plan(
        raw,
        calendar,
        book,
        master,
        d,
        execution,
        strategy="screen" if soft_weights is None else "soft",
    )
    if soft_weights is not None and expected["status"] == "REBALANCE":
        np.testing.assert_allclose(
            [plan["signal_weights"][r] for r in ALL], soft_weights, rtol=0, atol=1e-11
        )
    for key in ("orders", "target", "raw_target", "status", "screened_out"):
        if plan.get(key) != expected.get(key):
            raise ValueError(f"Point-in-time snapshot differs at {d}: {key}")


def execution_prices(plan, today, delayed_entry):
    """Only dependent risk increases use the closing print in the stress case."""
    return {
        o["code"]: float(
            today[o["code"]].close
            if delayed_entry and o["depends_on"]
            else today[o["code"]].open
        )
        for o in plan["orders"]
    }


def replay(
    m,
    scores,
    lag,
    guarded,
    snapshot_data=None,
    *,
    filter_low=True,
    delayed_entry=False,
    fee_bp=2,
    attribution_weights=None,
):
    if not 0 <= fee_bp <= 100 or (not guarded and (delayed_entry or fee_bp != 2)):
        raise ValueError("Stress scenarios require guarded ledgers and valid fees")
    calendar = m.days.strftime("%Y-%m-%d").tolist()
    first = m.days.get_loc(pd.Timestamp(ANCHOR))
    reference_positions = {}

    def weights(t, history):
        return screened_target(
            scores[t], history, np.ones(len(ALL), dtype=bool), filter_low=filter_low
        )

    if attribution_weights is not None and not guarded:
        raise ValueError("Attribution is limited to simulated guarded ledgers")
    benchmark = simulate(
        m,
        lag=lag,
        weights_at=weights,
        finish="2026-11-30",
        position_log=reference_positions,
    )
    benchmark_equity = CAPITAL * (1 + benchmark.net).cumprod()
    positions, pending = {}, {}
    old_marks = np.zeros(len(ALL))
    root_index = {root: i for i, root in enumerate(ALL)}
    equity, prior_mark = CAPITAL, 0.0
    rows = []
    for t in range(first, len(m.days)):
        date, today = m.days[t], m.quotes[t]
        rejected = blocked = rolls = filled = planned = 0
        after = positions
        prices = {}
        shifted = 0
        if t in pending:
            plan = pending[t]
            codes = [o["code"] for o in plan["orders"]]
            previous = {c: float(m.quotes[t - 1][c].settle) for c in codes}
            prices = execution_prices(plan, today, delayed_entry)
            _, review = preview_open(plan, date.date().isoformat(), previous, prices)
            shifted = sum(
                1
                for o in plan["orders"]
                if delayed_entry
                and o["depends_on"]
                and review["states"][o["id"]] == "FILLED"
            )
            after = review["actual_from_reports"]
            for state in review["states"].values():
                rejected += int(state == "REJECTED")
                blocked += int(state == "BLOCKED")
                filled += int(state == "FILLED")
            original = {c[:2]: c for c in positions}
            rolls = sum(c[:2] in original and c != original[c[:2]] for c in after)
        paid = turnover = mark = 0.0
        marks, cash = np.zeros(len(ALL)), np.zeros(len(ALL))
        for c in sorted(set(positions) | set(after)):
            q, mult = today[c], ALL[c[:2]]
            j = root_index[c[:2]]
            change = after.get(c, 0) - positions.get(c, 0)
            if q.left < 1:
                raise ValueError(
                    f"Delivery month entered {c} {date} {q.left} {guarded} {lag}"
                )
            if change:
                trade = change * mult * prices[c]
                cash[j] += trade + abs(trade) * fee_bp / 10000
                paid += trade
                turnover += abs(trade)
            marks[j] += after.get(c, 0) * mult * q.settle
            mark += after.get(c, 0) * mult * q.settle
        previous_equity = equity
        equity += mark - prior_mark - paid - turnover * (fee_bp / 10000)
        prior_mark, positions = mark, after
        delta = abs(equity - benchmark_equity.at[date])
        mismatch = int(positions != reference_positions[date])
        if not guarded and (
            mismatch
            or delta > 0.0001
            or rejected != benchmark.at[date, "rejected"]
            or rolls != benchmark.at[date, "rolls"]
        ):
            raise ArithmeticError(f"Screen position, execution or NAV mismatch {date}")
        decision = (t - first) % 5 == 0 and t + lag < len(m.days)
        if (decision or guarded) and t + lag < len(m.days):
            book = {
                "book": "paper" if filter_low else "control",
                "as_of": date.date().isoformat(),
                "equity_cny": float(equity),
                "available_cny": float(max(0.0, equity - 0.20 * mark)),
                "positions": positions,
                "pending_orders": 0,
                "mode": "run",
                "settlement_confirmed": True,
            }
            rules = {c: (0.20, 10000, True) for c in today} if guarded else None
            plan = plan_day(
                m,
                t,
                scores,
                book,
                m.days[t + lag].date().isoformat(),
                (t - first) % 5,
                rules,
                research=not guarded,
                filter_low=filter_low,
                weights_override=(
                    attribution_weights(t)
                    if decision and attribution_weights is not None
                    else None
                ),
            )
            if decision and guarded and snapshot_data is not None:
                check_snapshot(
                    snapshot_data,
                    m,
                    t,
                    book,
                    calendar,
                    plan,
                    attribution_weights(t) if attribution_weights is not None else None,
                )
            if plan["orders"]:
                pending[t + lag] = plan
            planned = len(plan["orders"])
        rows.append(
            {
                "date": date,
                "decision": int(decision),
                "planned": planned,
                "filled": filled,
                "rolls": rolls,
                "rejected": rejected,
                "blocked": blocked,
                "shifted": shifted,
                "mismatch": mismatch,
                "difference": delta,
                "ret": equity / previous_equity - 1,
            }
        )
        if attribution_weights is not None:
            contribution = (marks - old_marks - cash) / previous_equity
            if abs(contribution.sum() - rows[-1]["ret"]) > 1e-10:
                raise ArithmeticError("Per-product P&L mismatch")
            rows[-1]["turnover"] = turnover / previous_equity
            rows[-1]["exposure"] = mark / equity
            rows[-1].update(dict(zip(ALL, contribution)))
            old_marks = marks
    return pd.DataFrame(rows).set_index("date")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--results", type=Path, default=Path("results_v2"))
    p.add_argument(
        "--snapshots",
        action="store_true",
        help="Recompute each decision from its own 121 daily bars",
    )
    args = p.parse_args()
    panel = pd.read_csv(args.cache / "expanded.csv.gz", parse_dates=["date"])
    check(panel, ALL)
    m = prepare(panel, ALL)
    scores = signal(m.slope)
    rows = []
    for tag, lag, guard in [
        ("parity", 1, False),
        ("delayed", 2, False),
        ("guarded", 1, True),
    ]:
        snapshot_data = panel.set_index("date") if args.snapshots and guard else None
        x = replay(m, scores, lag, guard, snapshot_data)
        for period, a, b in [
            ("all", "2016", "2026"),
            ("forward", "2019", "2025"),
            ("extension", "2026", "2026"),
        ]:
            y = x.loc[a:b]
            nav = (1 + y.ret).cumprod()
            row = {
                "profile": tag,
                "period": period,
                "days": len(y),
                "decisions": y.decision.sum(),
                "intents": y.planned.sum(),
                "filled": y.filled.sum(),
                "rolls": y.rolls.sum(),
                "rejected": y.rejected.sum(),
                "blocked": y.blocked.sum(),
                "days_different": y.mismatch.sum(),
                "peak_equity_diff": y.difference.max(),
                "cumulative": nav.iloc[-1] - 1,
                "cagr": nav.iloc[-1] ** (12 / len(y.resample("ME"))) - 1,
                "max_dd": (nav / nav.cummax().clip(lower=1.0) - 1).min(),
            }
            if period == "all" and row["intents"] != sum(
                row[k] for k in ["filled", "rejected", "blocked"]
            ):
                raise ArithmeticError("Unreconciled intents")
            rows.append(row)
    if args.snapshots:
        print("All scheduled snapshots match the full-history replay")
    result = pd.DataFrame(rows)
    args.results.mkdir(exist_ok=True, parents=True)
    result.to_csv(args.results / "intent_replay.csv", index=False, float_format="%.10g")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
