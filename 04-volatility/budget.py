"""Borrow-free annual alert budgeting from the contemporaneous morning volatility regime."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from threadpoolctl import threadpool_limits

from alerts_v3 import evaluate
from features import load
from monitor import QUOTA


def slots(balance, shock, cap=12, available=20):
    """Use only current shock and opening balance. Reset balance at each year start."""
    if not np.isfinite(shock) or not 0 <= balance <= cap or available < 0:
        raise ValueError("Invalid state")
    take = QUOTA
    if shock <= 0.75 and balance < cap:
        take -= 1
    elif shock > 1.5:
        take += min(balance, QUOTA)
    take = min(take, available)
    return take, min(cap, balance + QUOTA - take)


def ledger(x, cap):
    g = x.groupby("date", sort=True)
    if not g.market_shock.nunique().eq(1).all():
        raise ValueError("Expected one shock per day")
    days = g.agg(shock=("market_shock", "first"), names=("code", "size"))
    if days.names.min() < 8:
        raise ValueError("This evaluation needs at least eight candidates daily")
    balance = 0
    year = None
    records = []
    for date, r in days.iterrows():
        if date.year != year:
            balance = 0
            year = date.year
        n, balance = slots(balance, r.shock, cap, int(r.names))
        records.append([date, n, balance, r.shock])
    result = pd.DataFrame(
        records, columns=["date", "slots", "balance", "shock"]
    ).set_index("date")
    remaining = (QUOTA - result.slots).groupby(result.index.year).cumsum()
    if not remaining.eq(result.balance).all() or (remaining < 0).any():
        raise ValueError("Invalid budget path")
    return result


def budget_daily(df, name, cap):
    x = df.sort_values(["date", "code"])
    day = ledger(x, cap)
    ranks = x.groupby("date")[name].rank(ascending=False, method="first")
    fixed = ranks <= QUOTA
    use = ranks <= x.date.map(day.slots)
    if not fixed.equals(x[name + "_flag"]):
        raise ValueError("Baseline rank changed")
    day["events"] = x.event.groupby(x.date).sum()
    day["hits"] = (use * x.event).groupby(x.date).sum()
    day["base"] = (fixed * x.event).groupby(x.date).sum()
    day["gain"] = day.hits - day.base
    return day


def stats(day):
    n = len(day)
    starts = np.random.default_rng(120).integers(n, size=(3000, (n + 19) // 20))
    idx = ((starts[:, :, None] + np.arange(20)) % n).reshape(len(starts), -1)[:, :n]
    lo, hi = np.quantile(day.gain.to_numpy()[idx].mean(1), [0.025, 0.975])
    return {
        "days": n,
        "events": int(day.events.sum()),
        "fixed_slots": n * QUOTA,
        "used": day.slots.sum(),
        "saved": (QUOTA - day.slots).clip(lower=0).sum(),
        "redeemed": (day.slots - QUOTA).clip(lower=0).sum(),
        "peak": day.slots.max(),
        "extra_days": (day.slots > QUOTA).sum(),
        "fixed_hits": int(day.base.sum()),
        "hits": int(day.hits.sum()),
        "lost": int((-day.gain).clip(lower=0).sum()),
        "added": int(day.gain.clip(lower=0).sum()),
        "gain": int(day.gain.sum()),
        "precision": day.hits.sum() / day.slots.sum(),
        "recall": day.hits.sum() / day.events.sum(),
        "gain_day": day.gain.mean(),
        "lo": lo,
        "hi": hi,
    }


def save(x, out):
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    for name in ["Risk", "Direct"]:
        for cap in [12, 4, 20]:
            d = budget_daily(x, name, cap)
            groups = {"full": d, "2020-2025": d[d.index.year < 2026]}
            groups.update({str(k): g for k, g in d.groupby(d.index.year)})
            for w, g in groups.items():
                rows.append(dict(model=name, cap=cap, window=w, **stats(g)))
    t = pd.DataFrame(rows)
    t.to_csv(out / "budget.csv", index=False, float_format="%.9f")
    print(t[t.window == "full"].to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("results_v3"))
    args = p.parse_args()
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    with threadpool_limits(limits=2):
        x, _ = evaluate(load(args.data, end="2026-08-01"))
        save(x, args.out)
