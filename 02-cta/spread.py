"""Exploratory calendar-spread extension; positions in matched units of one commodity."""
from collections import defaultdict
from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from engine import CAPITAL, book_leg


@dataclass
class Pairs:
    legs: list
    limits: np.ndarray
    scores: dict


def choose_pairs(m):
    roots = list(m.multipliers)
    shape = (len(m.days), len(roots))
    limits = np.zeros(shape, dtype=int)
    slope = np.full(shape, np.nan)
    curve = slope.copy()
    daily = slope.copy()
    legs = []
    for i, (day, quotes) in enumerate(zip(m.days, m.quotes)):
        scale = 2 if day.year < 2020 else 1
        by_root = defaultdict(list)
        for q in quotes.values():
            if q.left > 0 and q.volume >= 300 * scale and q.oi >= 1000 * scale:
                by_root[q.root].append(q)
        row = []
        for j, root in enumerate(roots):
            if i and legs[-1][j]:
                a, b = legs[-1][j]
                daily[i, j] = (math.log(quotes[a].settle / m.quotes[i-1][a].settle)
                               - math.log(quotes[b].settle / m.quotes[i-1][b].settle))
            f = quotes[m.leaders[i, j]]
            later = [q for q in by_root[root] if q.month > f.month]
            if not later or f not in by_root[root] or i < 4:
                row.append(None)
                continue
            g = max(later, key=lambda q: (q.oi, -q.month))
            row.append((f.code, g.code))
            for code in (f.code, g.code):
                volumes = [m.quotes[d][code].volume / (2 if m.days[d].year < 2020 else 1)
                           if code in m.quotes[d] else 0 for d in range(i-4, i+1)]
                capacity = int(np.median(volumes) * .0025)
                limits[i, j] = capacity if code == f.code else min(limits[i, j], capacity)
            slope[i, j] = 12 * math.log(f.settle / g.settle) / (g.month - f.month)
            earlier = [q for q in by_root[root] if q.month < f.month]
            if earlier:
                k = max(earlier, key=lambda q: (q.oi, q.month))
                curve[i, j] = 12 * math.log(k.settle / f.settle) / (f.month - k.month) - slope[i, j]
        legs.append(row)
    def smoothed(x):
        return pd.DataFrame(x).rolling(10, min_periods=5).mean().fillna(0).to_numpy()

    series = pd.DataFrame(daily).rolling(60, min_periods=45)
    momentum = np.tanh(series.sum() / (series.std().clip(lower=.001) * np.sqrt(60)))
    mom = momentum.fillna(0).to_numpy()
    bend = np.tanh(smoothed(curve) / .10)
    scores = {"mix": .5 * (mom + bend), "momentum": mom, "curvature": bend,
              "slope": np.tanh(smoothed(slope) / .10), "always": np.ones(shape)}
    return Pairs(legs, limits, scores)


def match_pair(prior, target, prev, today, mult, limit=.035):
    """Netted contract changes. All-or-none fill assumption across the entire root."""
    codes = sorted(set(prior) | set(target))
    if sum(prior.values()) or sum(target.values()):
        raise ValueError("Spread must be quantity-neutral")
    if any(today[c].left < 1 for c in codes):
        raise ValueError(f"Delivery month reached for {codes} on {today[codes[0]].date}")
    failed = any(target.get(c, 0) != prior.get(c, 0) and (
        not today[c].open > 0 or abs(today[c].open / prev[c].settle - 1) >= limit)
        for c in codes)
    end = prior if failed else target
    gross = turnover = peak_volume = 0.
    for c in codes:
        old, new = prior.get(c, 0), end.get(c, 0)
        n, pnl, traded, rejected = book_leg(today[c], prev[c].settle, old, new, mult, limit)
        if rejected or n != new:
            raise ArithmeticError("Pair match inconsistent")
        gross += pnl
        turnover += traded
        if traded:
            if not today[c].volume > 0:
                raise ArithmeticError("Zero-volume fill")
            peak_volume = max(peak_volume, abs(new - old) / today[c].volume)
    return end, gross, turnover, peak_volume, int(failed)


def simulate_spreads(m, pairs, model="mix", fee_bp=2, lag=1, start="2016", limit=.035):
    if lag not in (1, 2):
        raise ValueError("Lag must be one or two trading days")
    roots = list(m.multipliers)
    equity = CAPITAL
    holdings = {r: {} for r in roots}
    plans, rows = {}, []
    pending_exit = set()
    first = m.days.searchsorted(start)
    for t in range(first, len(m.days)):
        day, today = m.days[t], m.quotes[t]
        gross = turnover = rejected = rolls = max_part = 0.
        signed, attribution, exposure = [], [], 0.
        for root in roots:
            prior = holdings[root]
            target = plans[t][root] if t in plans else prior
            if root in pending_exit:
                target = {}
            mult = m.multipliers[root]
            end, pnl, amount, part, blocked = match_pair(prior, target, m.quotes[t-1], today, mult, limit)
            # An old spread can lose liquidity before the next review. Retry an
            # unsuccessful exit each session; do not retry stale opening orders.
            if blocked and prior and prior.keys() != target.keys():
                pending_exit.add(root)
            elif not blocked:
                pending_exit.discard(root)
            max_part = max(max_part, part * (2 if day.year < 2020 else 1))
            gross += pnl
            turnover += amount
            rejected += blocked
            attribution.append((pnl - fee_bp * amount / 10000) / equity)
            if prior and end and prior.keys() != end.keys():
                rolls += 1
            notionals = [lots * mult * today[c].settle for c, lots in end.items()]
            exposure += sum(map(abs, notionals))
            signed.append(sum(notionals))
            holdings[root] = end
        net = gross - fee_bp * turnover / 10000
        if not np.isclose(sum(attribution), net / equity, atol=1e-10) or equity + net <= 0:
            raise ArithmeticError("Spread ledger mismatch")
        rows.append([day, net / equity, gross / equity, turnover / equity,
                     exposure / (equity + net), rejected, rolls, max_part,
                     *attribution, *(v / (equity + net) for v in signed)])
        equity += net
        if (t - first) % 5 == 0:
            plan = {}
            for j, root in enumerate(roots):
                plan[root] = {}
                if pairs.legs[t][j] is None:
                    continue
                a, b = pairs.legs[t][j]
                pair_unit = m.multipliers[root] * (today[a].settle + today[b].settle)
                raw = equity * (1.5 / len(roots)) * pairs.scores[model][t, j] / pair_unit
                cap = pairs.limits[t, j]
                lots = int(max(-cap, min(cap, raw)))
                if lots:
                    plan[root] = {a: lots, b: -lots}
            plans[t+lag] = plan
    cols = ["date", "net", "gross", "turnover", "exposure", "rejected", "rolls",
            "participation", *roots, *(f"w_{r}" for r in roots)]
    return pd.DataFrame(rows, columns=cols).set_index("date")
