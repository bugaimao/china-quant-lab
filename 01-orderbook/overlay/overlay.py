"""Daily inventory overlay from immutable Shenzhen L1 snapshots. Aggregate exports only."""

import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

START = 9 * 3600 + 30 * 60 + 15
DECISION = 9 * 3600 + 45 * 60
EXIT = 14 * 3600 + 40 * 60
STOP = 14 * 3600 + 57 * 60
LOT = 100
CAP = 20000
BASE = 5000
DEPTH = 5


@dataclass(frozen=True)
class Config:
    name: str
    delay: int = 15
    share: float = 1.0
    commission_bp: float = 2.5
    impact_bp: float = 0.0
    failed_reserve: float = 0.2
    gate: str = "main"


CASES = [
    Config("main"),
    Config("lag30", delay=30),
    Config("half_depth", share=0.5),
    Config("impact_2bp", impact_bp=2),
    Config("commission_5bp", commission_bp=5),
    Config("mark_only", failed_reserve=0),
    Config("stress_rebuy", failed_reserve=0.4),
    Config("shock_only", gate="shock"),
    Config("no_book", gate="pullback"),
    Config("no_pullback", gate="pressure"),
    Config("continuation", gate="buy"),
    Config("buy_lag30", gate="buy", delay=30),
    Config("buy_half_depth", gate="buy", share=0.5),
    Config("buy_impact_2bp", gate="buy", impact_bp=2),
    Config("buy_commission_5bp", gate="buy", commission_bp=5),
    Config("buy_mark_only", gate="buy", failed_reserve=0),
    Config("buy_stress", gate="buy", failed_reserve=0.4),
]


def fees(day, amount, sell, commission_bp=2.5):
    stamp = (0.001 if day < "2023-08-28" else 0.0005) if sell else 0.0
    transfer = 0.00002 if day < "2022-04-29" else 0.00001
    return max(5.0, commission_bp * amount / 1e4) + (stamp + transfer) * amount


def lot(mid):
    return min(BASE, int(CAP / (LOT * mid)) * LOT)


def extract(path):
    """Use exchange publication times and one row per clock slot."""
    fields = ["symbol", "available_at", "source_event_time", "missing_depth", "stale"]
    fields += ["bid_price_1", "ask_price_1"]
    fields += [f"{s}_volume_{i}" for s in ["bid", "ask"] for i in range(1, DEPTH + 1)]
    tab = pq.read_table(path, columns=fields)
    symbol = path.stem
    if tab["symbol"].unique().to_pylist() != [symbol]:
        raise ValueError("ticker mismatch")
    av = pd.DatetimeIndex(tab["available_at"].to_pandas()).tz_convert("Asia/Shanghai")
    ev = pd.DatetimeIndex(tab["source_event_time"].to_pandas()).tz_convert(
        "Asia/Shanghai"
    )
    age = (av - ev).total_seconds().to_numpy()
    clock = (av.as_unit("s").asi8 + 8 * 3600) % 86400
    if (
        not av.is_monotonic_increasing
        or av.has_duplicates
        or (clock % 15).any()
        or not np.isfinite(age).all()
        or (age < 0).any()
    ):
        raise ValueError("invalid publication grid")
    _, first = np.unique(av.normalize().as_unit("s").asi8, return_index=True)
    dates = av[first].strftime("%Y-%m-%d").to_numpy()
    span = (
        (clock >= START) & (clock < STOP) & ((clock <= DECISION + 30) | (clock > EXIT))
    )
    ix = np.flatnonzero(span)
    clock = clock[ix]

    def col(name):
        return np.nan_to_num(tab[name].cast("double").to_numpy()[ix])

    bid, ask = col("bid_price_1"), col("ask_price_1")
    bv, avol = col("bid_volume_1"), col("ask_volume_1")
    bsum = sum(col(f"bid_volume_{i}") for i in range(1, DEPTH + 1))
    asum = sum(col(f"ask_volume_{i}") for i in range(1, DEPTH + 1))
    imb = (bsum - asum) / np.maximum(1, bsum + asum)
    # Strict age <15 s ensures a source print after the preceding grid boundary.
    live = (age[ix] < 15) & (~tab["stale"].to_numpy()[ix])
    valid = (
        live
        & ~tab["missing_depth"].to_numpy()[ix]
        & (ask > bid)
        & (bid > 0)
        & (bv > 0)
        & (avol > 0)
    )
    mid = (bid + ask) / 2
    can_sell = live & (bid > 0) & (bv > 0) & ((ask > bid) | (ask == 0))
    cuts = np.searchsorted(ix, np.r_[first, len(span)])
    rows = []
    for day, a, b in zip(dates, cuts[:-1], cuts[1:], strict=True):
        row = {"day": day, "symbol": symbol, "eligible": False}
        rows.append(row)
        open_times = clock[a:b]
        stop = a + np.searchsorted(open_times, DECISION, side="right")
        if (
            stop - a < 45
            or clock[a] != START
            or not valid[a]
            or valid[a:stop].sum() < 45
            or clock[stop - 1] != DECISION
            or clock[stop - 4] != DECISION - 45
            or not valid[stop - 4 : stop].all()
        ):
            continue
        end = mid[stop - 1]
        qty = lot(end)
        if qty < LOT:
            continue
        high = mid[a:stop][valid[a:stop]].max()
        row.update(
            eligible=True,
            mid=end,
            qty=qty,
            shock=(end / mid[a] - 1) * 1e4,
            pull=(1 - end / high) * 1e4,
            imb=imb[stop - 4 : stop].mean(),
            spread=(ask[stop - 1] - bid[stop - 1]) * 1e4 / end,
        )
        # Store possible executions independently of signal selection.
        for delay, share in [(15, 1.0), (30, 1.0), (15, 0.5)]:
            key = suffix(delay, share)
            j = a + np.searchsorted(open_times, DECISION + delay)
            if j >= b or clock[j] != DECISION + delay or not valid[j]:
                continue
            f = a + np.searchsorted(open_times, EXIT + delay)
            if share * bv[j] >= qty:
                row["sale" + key] = bid[j]
                ok = np.flatnonzero(valid[f:b] & (avol[f:b] * share >= qty))
                if len(ok):
                    k = f + ok[0]
                    row["buy" + key] = ask[k]
                    row["wait" + key] = int(clock[k] - EXIT - delay)
                else:
                    marks = np.maximum(bid[f:b], ask[f:b])
                    marks = marks[marks > 0]
                    row["mark" + key] = marks[-1] if len(marks) else 0.0
            if share * avol[j] >= qty:
                row["add" + key] = ask[j]
                ok = np.flatnonzero(can_sell[f:b] & (bv[f:b] * share >= qty))
                if len(ok):
                    k = f + ok[0]
                    row["reduce" + key] = bid[k]
                    row["late" + key] = int(clock[k] - EXIT - delay)
                else:
                    marks = np.where(bid[f:b] > 0, bid[f:b], ask[f:b])
                    marks = marks[marks > 0]
                    row["longmark" + key] = marks[-1] if len(marks) else 0.0
    return pd.DataFrame(rows)


def suffix(delay, share):
    return f"_{delay}_{int(share * 100)}"


def signal(x, gate):
    if gate == "buy":
        return (x.relative >= 300) & (x.spread <= 20) & (x.imb > 0)
    shock = (x.relative >= 100) & (x.spread <= 20)
    if gate in ("main", "pullback"):
        shock &= x.pull >= 15
    if gate in ("main", "pressure"):
        shock &= x.imb < 0
    return shock


def execute(r, cfg):
    key = suffix(cfg.delay, cfg.share)
    long = cfg.gate == "buy"
    entry = r.get(("add" if long else "sale") + key, np.nan)
    cost = cfg.impact_bp / 1e4
    if not np.isfinite(entry):
        return {
            "filled": False,
            "failed": False,
            "pnl": 0.0,
            "gross": 0.0,
            "retry": False,
        }
    close = r.get(("reduce" if long else "buy") + key, np.nan)
    failed = not np.isfinite(close)
    if failed:
        mark = r[("longmark" if long else "mark") + key] or entry
        if cfg.failed_reserve == 0:
            close = mark
        elif long:
            close = min(mark, entry * (1 - cfg.failed_reserve))
        else:
            close = max(mark, entry * (1 + cfg.failed_reserve))
    sale, buy = (close, entry) if long else (entry, close)
    sell_amt = sale * r["qty"]
    buy_amt = buy * r["qty"]
    gross = sell_amt - buy_amt
    pnl = (
        gross
        - fees(r["day"], sell_amt, True, cfg.commission_bp)
        - fees(r["day"], buy_amt, False, cfg.commission_bp)
        - cost * (sell_amt + buy_amt)
    )
    return {
        "filled": True,
        "failed": failed,
        "pnl": pnl,
        "gross": gross,
        "retry": not failed and r[("late" if long else "wait") + key] > 0,
    }


def panel(data):
    x = data.sort_values(["day", "symbol"])
    x = x[x.eligible].copy()
    group = x.groupby("day").shock
    x["relative"] = x.shock - group.transform("median")
    return x[group.transform("size") >= 4]


def replay(x, cfg):
    stopped = set()
    rows = []
    for r in x[signal(x, cfg.gate)].to_dict("records"):
        if r["symbol"] in stopped:
            continue
        result = execute(r, cfg)
        if result["failed"]:
            stopped.add(r["symbol"])
        rows.append({"day": r["day"], "symbol": r["symbol"], "budget": CAP, **result})
    return pd.DataFrame(
        rows,
        columns=[
            "day",
            "symbol",
            "budget",
            "filled",
            "failed",
            "pnl",
            "gross",
            "retry",
        ],
    )


def bounds(z, days):
    """Circular moving-block bootstrap, resampling whole trading days."""
    if z.empty:
        return np.nan, np.nan, 0.0
    daily = (
        z.groupby("day")[["pnl", "budget"]]
        .sum()
        .reindex(days, fill_value=0)
        .to_numpy(float)
    )
    n = len(daily)
    rng = np.random.default_rng(123)
    ix = (rng.integers(n, size=(2000, (n + 4) // 5, 1)) + np.arange(5)) % n
    totals = daily[ix.reshape(2000, -1)[:, :n]].sum(axis=1)
    nonempty = totals[:, 1] > 0
    lo, hi = np.quantile(
        totals[nonempty, 0] / totals[nonempty, 1] * 1e4, [0.025, 0.975]
    )
    return lo, hi, nonempty.mean()


def summary(z, days, raw, qualified, signals, cfg):
    n = len(z)
    count = int(z.filled.sum())
    budget = n * CAP
    lo, hi, coverage = bounds(z, days)
    curve = np.r_[0, z.groupby("day").pnl.sum().to_numpy(float).cumsum()]
    return {
        "case": cfg.name,
        "stock_days": raw,
        "eligible": qualified,
        "signals": signals,
        "blocked_after_failure": signals - n,
        "attempts": n,
        "attempt_pct": 100 * n / raw,
        "tickers": z.symbol.nunique(),
        "active_days": z.day.nunique(),
        "entered": count,
        "no_fill": n - count,
        "delayed_exit": int(z.retry.sum()),
        "unclosed": int(z.failed.sum()),
        "win_pct_entered": 100 * (z.pnl > 0).sum() / count if count else np.nan,
        "direction_pct_entered": 100 * (z.gross > 0).sum() / count if count else np.nan,
        "pnl_cny": z.pnl.sum(),
        "drawdown_cny": (curve - np.maximum.accumulate(curve)).min(),
        "gross_bp": 1e4 * z.gross.sum() / budget if n else np.nan,
        "net_bp": 1e4 * z.pnl.sum() / budget if n else np.nan,
        "ci_lo": lo,
        "ci_hi": hi,
        "nonempty_bootstrap_pct": coverage * 100,
        "worst_attempt_bp": 1e4 * z.pnl.min() / CAP if n else np.nan,
        "worst_day_cny": min(0, z.groupby("day").pnl.sum().min()) if n else 0.0,
        "net_bp_zero_best_day": (z.pnl.sum() - z.groupby("day").pnl.sum().max())
        * 1e4
        / budget
        if n
        else np.nan,
    }


def evaluate(data, group):
    x = panel(data)
    rows = []
    for cfg in CASES:
        trades = replay(x, cfg)
        signals = x[signal(x, cfg.gate)]
        for name, start, stop in [
            ("development", "2022", "2023"),
            ("validation", "2023", "2023-07"),
            ("test", "2023-07", "2024"),
        ]:

            def slice_period(frame, start=start, stop=stop):
                return frame[(frame.day >= start) & (frame.day < stop)]

            base = slice_period(data)
            days = sorted(base.day.unique())
            if not days:
                continue
            z = slice_period(trades)
            rows.append(
                {
                    "group": group,
                    "period": name,
                    "names": data.symbol.nunique(),
                    **summary(
                        z,
                        days,
                        len(base),
                        len(slice_period(x)),
                        len(slice_period(signals)),
                        cfg,
                    ),
                }
            )
    return rows


def run(folder, manifest, out, wait=0):
    entries = json.loads(manifest.read_text("utf8"))
    if len(entries) != 289:
        raise ValueError("Expected a full 289-symbol manifest")
    deadline = time.monotonic() + wait
    rows = []
    if len({item["path"] for item in entries}) != len(entries):
        raise ValueError("Repeated symbol")
    all_frames = []
    for group, items in [
        ("pilot", entries[:6]),
        ("expansion", entries[6:53]),
        ("holdout", entries[53:]),
    ]:
        frames = []
        for item in items:
            path = folder / item["path"]
            while not path.exists() and time.monotonic() < deadline:
                time.sleep(2)
            if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError(f"Checksum mismatch: {path.name}")
            frames.append(extract(path))
            print(group, path.name, flush=True)
        if frames:
            rows.extend(evaluate(pd.concat(frames, ignore_index=True), group))
            all_frames.extend(frames)
    if len(all_frames) == 289:
        rows.extend(evaluate(pd.concat(all_frames, ignore_index=True), "pooled"))
    results = pd.DataFrame(rows)
    out.mkdir(exist_ok=True, parents=True)
    results.to_csv(
        out / "overlay.csv", index=False, float_format="%.6f", lineterminator="\n"
    )
    print(results[results.case == "main"].to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("../data"))
    p.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "universe.json",
    )
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument(
        "--wait",
        type=int,
        default=0,
        help="Seconds to allow for downloads already running",
    )
    args = p.parse_args()
    run(args.data, args.manifest, args.out, args.wait)
