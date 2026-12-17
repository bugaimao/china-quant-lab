"""Calendar-aware contract selection, signals and integer-lot futures ledger."""
from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from shfe_data import MULT

ROOTS = list(MULT)
LOT = np.array(list(MULT.values()))
CAPITAL = 20_000_000
ANN = 242


def contract_month(code):
    return (2000 + int(code[-4:-2])) * 12 + int(code[-2:])


@dataclass
class Market:
    days: pd.DatetimeIndex
    quotes: list
    leaders: np.ndarray
    returns: np.ndarray
    trend: np.ndarray
    carry: np.ndarray
    coverage: pd.DataFrame


def prepare(panel):
    """Compute only trailing features. All arrays share the same date and root order."""
    panel = panel.sort_values(["date", "code"]).reset_index(drop=True)
    dates = pd.DatetimeIndex(panel.date.unique())
    panel["month"] = panel.code.map({c: contract_month(c) for c in panel.code.unique()})
    panel["left"] = panel.month - (panel.date.dt.year * 12 + panel.date.dt.month)
    # Use yesterday's selection to chain same-contract log returns, never price ratios
    # between contracts. A leadership change alone causes no artificial price move.
    keys = ["date", "root"]
    eligible = panel.loc[(panel.left >= 2) & (panel.volume > 0) & (panel.oi > 0)]
    ranked = eligible.sort_values(["oi", "month"], ascending=[False, True])
    front = ranked.drop_duplicates(keys)
    farther = ranked.merge(front[keys + ["month", "settle"]], on=keys, suffixes=("", "_front"))
    farther = farther.loc[farther.month > farther.month_front].drop_duplicates(keys)
    farther["slope"] = 12 * np.log(farther.settle_front / farther.settle) / (
        farther.month - farther.month_front)

    def wide(x, col):
        return x.pivot(index="date", columns="root", values=col).reindex(
            index=dates, columns=ROOTS)

    leaders = wide(front, "code")
    if leaders.isna().any().any():
        raise ValueError("Date without eligible front")
    quote_map = {day: {} for day in dates}
    for q in panel.itertuples(index=False):
        quote_map[q.date][q.code] = q
    quotes = list(quote_map.values())
    r = np.full(leaders.shape, np.nan)
    for t in range(1, len(dates)):
        for j, code in enumerate(leaders.values[t-1]):
            current = quotes[t][code]
            previous = quotes[t-1][code]
            r[t, j] = math.log(current.settle / previous.settle)
    returns = pd.DataFrame(r, index=dates, columns=ROOTS)
    vol = returns.rolling(60).std().clip(lower=.005)
    trend = sum(np.tanh(returns.rolling(h).sum() / (vol * np.sqrt(h))) for h in (60, 120)) / 2
    slope = wide(farther, "slope")
    carry = np.tanh(slope.fillna(0).rolling(5).mean() / .10)
    coverage = pd.DataFrame({"curve_available": slope.notna().mean(),
                             "front_changes": leaders.ne(leaders.shift()).sum() - 1,
                             "max_abs_log_return": returns.abs().max()})
    return Market(dates, quotes, leaders.to_numpy(), r, trend.to_numpy(), carry.to_numpy(), coverage)


def allocate(scores, history):
    """Inverse-vol tilt, covariance scaling, single-name and gross notional limits."""
    cov = np.cov(history, rowvar=False) * ANN
    cov = .75 * cov + .25 * np.diag(np.diag(cov))
    raw = scores / np.maximum(np.sqrt(np.diag(cov)), .08)
    w = raw * (.10 / max(np.sqrt(raw @ cov @ raw), 1e-10))
    w = np.clip(w, -.30, .30)
    return w / max(1., np.abs(w).sum() / 1.5)


def book_leg(q, previous_settle, old, target, multiplier, limit):
    """Mark existing lots for the full day, then add the open-to-settle delta."""
    change = target - old
    rejected = False
    if change:
        if not q.open > 0 or abs(q.open / previous_settle - 1) >= limit:
            rejected = True
            change = 0
    fills = change * multiplier
    gross = old * multiplier * (q.settle - previous_settle)
    turnover = 0.
    if fills:
        gross += fills * (q.settle - q.open)
        turnover = abs(fills) * q.open
    if not np.isfinite(gross) or not q.settle > 0:
        raise ValueError("Invalid mark")
    return old + change, gross, turnover, rejected


def simulate(m, kind="blend", fee_bp=2., lag=1, cadence=5, limit=.035, band=.02,
             start="2016-01-01", finish="2025-12-31", liquidate=False):
    if lag < 1 or cadence < 1:
        raise ValueError("Invalid order schedule")
    scores = {"blend": .5 * (m.trend + m.carry), "trend": m.trend, "carry": m.carry,
              "long": np.ones_like(m.trend)}[kind]
    first = m.days.searchsorted(start)
    last = m.days.searchsorted(finish, side="right") - 1
    if first - lag < 120 or last <= first:
        raise ValueError("Need warmer history or non-empty interval")
    equity = CAPITAL
    holdings = {}
    orders = {}
    records = []
    for t in range(first, last + 1):
        date, quotes, previous = m.days[t], m.quotes[t], m.quotes[t-1]
        gross = turnover = exposure = rejected = rolls = 0
        contrib = np.zeros(len(ROOTS))
        cost = fee_bp / 10_000
        if liquidate and t == last:
            orders[t] = {}
        rebalance = t in orders
        for j, root in enumerate(ROOTS):
            old_code, old = holdings.get(root, (None, 0))
            code, target = orders[t].get(root, (None, 0)) if rebalance else (old_code, old)
            mult = MULT[root]
            if old and quotes[old_code].left < 1:
                raise ValueError(f"Delivery exposure: {date} {old_code}")

            legs = []
            if old and old_code != code:
                legs.append((old_code, old, 0))
            if code is not None:
                legs.append((code, old if old_code == code else 0, target))
            final_code, final_lots = None, 0
            for leg, before, requested in legs:
                n, pnl, amount, failed = book_leg(quotes[leg], previous[leg].settle,
                                                  before, requested, mult, limit)
                gross += pnl
                turnover += amount
                rejected += int(failed)
                contrib[j] += pnl - cost * amount
                if n:
                    final_code, final_lots = leg, n
                    exposure += abs(n) * mult * quotes[leg].settle
                if failed:
                    # Never open the replacement if closing the old leg failed.
                    break
            if old and final_lots and old_code != final_code:
                rolls += 1
            holdings[root] = (final_code, final_lots)

        net = gross - turnover * cost
        if not np.isclose(net, contrib.sum(), atol=1e-6) or equity + net <= 0:
            raise ArithmeticError("Ledger reconciliation failed")
        records.append([date, net / equity, gross / equity, turnover / equity,
                        exposure / (equity + net), rejected, rolls, *(contrib / equity)])
        equity += net

        if (t - first) % cadence == 0 and t + lag <= last:
            weights = allocate(scores[t], m.returns[t-59:t+1])
            if not np.isfinite(weights).all():
                raise ValueError("Non-finite target weights")
            planned = {}
            for j, root in enumerate(ROOTS):
                code = m.leaders[t, j]
                unit = LOT[j] * quotes[code].settle
                target = int(weights[j] * equity / unit)
                current, lots = holdings[root]
                if current == code and lots * target > 0 and abs(lots - target) * unit < band * equity:
                    target = lots
                if target:
                    planned[root] = (code, target)
            orders[t + lag] = planned
    if liquidate and any(lots for _, lots in holdings.values()):
        raise ValueError("Final liquidation rejected")
    return pd.DataFrame(records, columns=["date", "net", "gross", "turnover", "exposure",
                                          "rejected", "rolls", *ROOTS]).set_index("date")
