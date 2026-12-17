"""Replay one historical lunch break with the afternoon physically removed."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from features import FULL, load
from study import walk


def replay(data, day):
    year = day.year
    if year not in range(2020, 2026):
        raise ValueError("Choose a date within 2020–2025")
    z = load(data, cutoff=day + pd.Timedelta(hours=11, minutes=30))
    z = z.dropna(subset=FULL).copy()
    z = z[(z.date < day) & z.target.notna() | (z.date == day)].copy()
    if not z.date.eq(day).any():
        raise ValueError("No eligible observations. Check the trading calendar.")
    assert z.loc[z.date.eq(day), "target"].isna().all()
    z["target"] = z.target.clip(lower=1)
    result, _ = walk(z, first=year, last=year)
    today = result.loc[result.date.eq(day)].set_index("code")
    return np.sqrt(today[["Risk", "Contest"]]).sort_values("Risk", ascending=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--day", type=pd.Timestamp, default="2025-03-03")
    args = parser.parse_args()
    print("Forecast realized volatility (bp)")
    print(replay(args.data, args.day.normalize()).round(2))
