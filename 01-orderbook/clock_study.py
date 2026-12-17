"""Paired clock and order-flow sensitivity for already mandated orders."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from execution_eval import interval


def policies(fast, slow, mid):
    both = np.minimum(fast, slow)
    return {
        "early": np.zeros_like(fast, dtype=bool),
        "original": fast > 1,
        "average": (fast + slow) / 2 > 1,
        "joint": both > 1,
        "tick": both > 1 + 10 / mid,
    }


def payoffs(early, late):
    fill = np.isfinite(late)
    raw = np.where(np.isfinite(early), early, 100.0) - np.where(fill, late, 100.0)
    return raw, raw - fill, fill


def metrics(z, wait, old, fast, slow):
    mid = z.mid.to_numpy()
    tick = 10 / mid
    gross = (fast[0] + slow[0]) / 2
    net = (fast[1] + slow[1]) / 2
    fee = (fast[2].astype(float) + slow[2]) / 2
    return {
        "orders": np.ones(len(z), dtype=int),
        "wait": wait.astype(int),
        "gross": wait * gross,
        "fast": wait * fast[1],
        "slow": wait * slow[1],
        "mix": wait * net,
        "shock": wait * (net - fee * tick),
        "tick_cost": wait * fee * tick,
        "delta": (wait.astype(int) - old.astype(int)) * net,
        "loss10": wait * ((fast[1] < -10).astype(float) + (slow[1] < -10)) / 2,
        "gain10": wait * ((fast[1] > 10).astype(float) + (slow[1] > 10)) / 2,
        "loss_amount": wait * (np.minimum(fast[1], 0) + np.minimum(slow[1], 0)) / 2,
        "amount": mid * 500,
        "cash": wait * net * mid * 500 / 1e4,
    }


def collapse(labels, arrays):
    ids, keys = pd.factorize(labels, sort=True)
    if (ids < 0).any():
        raise ValueError("Missing group")
    return pd.DataFrame(
        {k: np.bincount(ids, weights=v) for k, v in arrays.items()}, index=keys
    )


def estimates(d):
    n = d.orders.sum()
    r = {k: d[k].sum() / n for k in d if k not in ("amount", "cash", "orders")}
    r.update(
        orders=int(n),
        waits=int(d.wait.sum()),
        notional=1e4 * d.cash.sum() / d.amount.sum(),
        cny_per_order=d.cash.sum() / n,
    )
    for k in ("fast", "slow", "mix", "delta", "shock"):
        for block in (5, 20):
            x = pd.DataFrame({"saved": d[k], "n": d.orders})
            r[f"{k}_lo{block}"], r[f"{k}_hi{block}"] = interval(x, length=block)
    return r


def study(z, out):
    out.mkdir(parents=True, exist_ok=True)
    fast = payoffs(z.early.to_numpy(), z.late.to_numpy())
    slow = payoffs(z.early30.to_numpy(), z.late30.to_numpy())
    choices = policies(z.fast.to_numpy(), z.slow.to_numpy(), z.mid.to_numpy())
    daily = []
    detail = []
    totals = []
    for label, wait in choices.items():
        arr = metrics(z, wait, choices["original"], fast, slow)
        byday = collapse(z.day, arr)
        totals.append({"rule": label, **estimates(byday)})
        daily.append(byday.rename_axis("day").reset_index().assign(rule=label))
        for cut, group in [
            ("stock", z.symbol),
            ("side", z.side),
            ("flow", np.sign(z.step).astype(int)),
            ("month", z.day // 100),
            ("session", z.minute < 720),
        ]:
            tmp = collapse(group, arr)
            detail.append(
                tmp.rename_axis("value").reset_index().assign(rule=label, cut=cut)
            )
    for key, x in (
        ("daily", pd.concat(daily)),
        ("groups", pd.concat(detail)),
        ("metrics", pd.DataFrame(totals)),
    ):
        x.to_csv(out / (key + ".csv"), index=False, float_format="%.13g")
    print(
        pd.DataFrame(totals)[
            [
                "rule",
                "wait",
                "fast",
                "slow",
                "mix",
                "delta",
                "delta_lo5",
                "delta_hi5",
                "shock",
                "loss10",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/clocks/paired.parquet"))
    p.add_argument("--out", type=Path, default=Path("results_v3"))
    a = p.parse_args()
    study(pd.read_parquet(a.data), a.out)
