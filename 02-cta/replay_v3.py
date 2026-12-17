"""Guarded attribution replay including the optional soft screen."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data_v2 import ALL
from engine import prepare
from learn import screened_target
from replay_orders import replay
from run_v2 import MASKS, signal
from shfe_data import check
from soft_model import soft_target


def policy(name, scores, trend, history, omit=None):
    keep = ~MASKS[omit] if omit else np.ones(len(ALL), dtype=bool)
    base = screened_target(scores, history, keep, False)
    if name == "long":
        return base
    if name == "trend":
        return screened_target(trend, history, keep)
    screen = screened_target(scores, history, keep)
    if name == "screen":
        return screen
    if name == "soft":
        return soft_target(scores, history, keep)
    if name != "allocation":
        raise ValueError(name)
    target = np.zeros_like(base)
    for members in MASKS.values():
        group = members & keep
        if not group.any():
            continue
        parts = base[group]
        total = screen[group].sum()
        if parts.sum() > 0:
            target[group] = total * parts / parts.sum()
    return target


def experiments():
    for name in ("long", "screen", "allocation", "trend", "soft"):
        yield name, name, None, False
    for omit in MASKS:
        for name in ("long", "screen", "soft"):
            yield f"{name}_no_{omit}", name, omit, False
    for name in ("long", "screen", "soft"):
        yield name + "_stress", name, None, True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--results", type=Path, default=Path("results_v3"))
    args = p.parse_args()
    panel = pd.read_csv(args.cache / "expanded.csv.gz", parse_dates=["date"])
    check(panel, ALL)
    m = prepare(panel, ALL)
    scores = signal(m.slope)
    original = pd.read_csv(
        Path(__file__).parent / "results_v2" / "guarded_daily.csv",
        index_col="date",
        parse_dates=["date"],
    )
    out = args.results
    out.mkdir(exist_ok=True, parents=True)
    records = {}

    for key, model, omit, stress in experiments():

        def weight(t, model=model, omit=omit):
            return policy(model, scores[t], m.trend[t], m.returns[t - 59 : t + 1], omit)

        book = replay(
            m,
            scores,
            1,
            True,
            filter_low=model != "long",
            delayed_entry=stress,
            fee_bp=5 if stress else 2,
            attribution_weights=weight,
        )
        if key in ("long", "screen"):
            if not book.index.equals(original.index):
                raise ValueError("Evaluation calendars differ")
            np.testing.assert_allclose(book.ret, original[key], rtol=0, atol=1e-12)
        if omit:
            excluded = np.array(list(ALL))[MASKS[omit]]
            np.testing.assert_equal(book[list(excluded)].abs().sum().sum(), 0.0)
        records[key] = book.ret
        if not omit and not stress:
            for root in ALL:
                records[f"{key}.{root}"] = book[root]
        for k in ("turnover", "exposure", "rolls", "rejected", "blocked"):
            records[f"{key}.{k}"] = book[k]
        forward = book.loc["2019":"2025"]
        cagr = (1 + forward.ret).prod() ** (1 / 7) - 1
        print(key, round(cagr, 6), round(forward.turnover.sum() / 7, 2), flush=True)
    export(pd.DataFrame(records), out)


def export(books, out):
    keys = [x[0] for x in experiments()]
    daily = books[keys].copy()
    for key in ("screen", "soft"):
        for group, mask in MASKS.items():
            daily[f"{key}.{group}"] = sum(
                books[f"{key}.{r}"] - books[f"long.{r}"]
                for r in np.array(list(ALL))[mask]
            )
    daily.to_csv(out / "daily.csv", index_label="date", float_format="%.15g")
    audit = []
    for key in keys:
        for year, frame in books.groupby(books.index.year):
            audit.append(
                {
                    "strategy": key,
                    "year": year,
                    "days": len(frame),
                    "turnover": frame[key + ".turnover"].sum(),
                    "exposure": frame[key + ".exposure"].mean(),
                    "rolls": frame[key + ".rolls"].sum(),
                    "rejected": frame[key + ".rejected"].sum(),
                    "blocked": frame[key + ".blocked"].sum(),
                }
            )
    pd.DataFrame(audit).to_csv(
        out / "operations.csv", index=False, float_format="%.12g"
    )


if __name__ == "__main__":
    main()
