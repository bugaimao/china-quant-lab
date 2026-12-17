"""Build each morning independently of afternoon label availability."""

import numpy as np
import pandas as pd

from fetch import CODES, verify

AM = np.arange(570, 691)
PM = np.arange(785, 901, 5)
HAR = ["lag1", "lag5", "lag22"]
NOW = HAR + ["am"]
EXTRA = [
    "am1",
    "last",
    "down",
    "jump",
    "drift",
    "range",
    "volume_shock",
    "am_shock",
    "market",
    "market_shock",
    "relative",
    "dispersion",
    "weekday",
]
FULL = NOW + EXTRA


def make_daily(raw, active_only=True, end="2026-01-01"):
    x = raw.loc[(raw.timestamp >= "2015-01-01") & (raw.timestamp < end)].copy()
    if x.timestamp.duplicated().any() or x.timestamp.dt.second.ne(0).any():
        raise ValueError("Timestamp alignment")
    x["date"] = x.timestamp.dt.normalize()
    x["minute"] = x.timestamp.dt.hour * 60 + x.timestamp.dt.minute
    c = x.pivot(index="date", columns="minute", values="close").sort_index()
    c = c.where((c > 0) & np.isfinite(c))
    a = c.reindex(columns=AM)
    p = c.reindex(columns=PM)
    v = x.pivot(index="date", columns="minute", values="volume").reindex(columns=AM)
    volume = v.where(v.ge(0)).sum(axis=1, min_count=len(AM))
    r = np.diff(np.log(a.to_numpy()[:, ::5]), axis=1) * 10000
    minute = np.diff(np.log(a.to_numpy()), axis=1) * 10000
    # Noon close anchors the first return, including the lunch break repricing.
    pm = np.diff(np.log(np.column_stack([a[690], p])), axis=1) * 10000
    z = pd.DataFrame(index=c.index)
    z["target"] = np.sum(pm**2, axis=1)
    z["am"] = np.sum(r**2, axis=1)
    z["am1"] = np.sum(minute**2, axis=1)
    z["last"] = np.sum(r[:, -6:] ** 2, axis=1)
    z["down"] = np.sum(np.minimum(r, 0) ** 2, axis=1) / (1 + z.am)
    z["jump"] = np.max(r**2, axis=1) / (1 + z.am)
    z["drift"] = np.sum(r, axis=1)
    z["range"] = np.log(a.max(axis=1) / a.min(axis=1)) * 10000
    if active_only:
        z = z.loc[volume.gt(0)].copy()
        volume = volume.loc[z.index]
    for n in [1, 5, 22]:
        z[f"lag{n}"] = z.target.shift(1).rolling(n).mean()
    z["volume_shock"] = (1 + volume) / (1 + volume.shift(1).rolling(22).mean())
    z["am_shock"] = (1 + z.am) / (1 + z.am.shift(1).rolling(22).mean())
    return z


def panel(daily):
    z = pd.concat(daily, names=["code", "date"]).reset_index()
    z["market"] = z.groupby("date").am.transform("median")
    z["market_shock"] = z.groupby("date").am_shock.transform("median")
    z["relative"] = (z.am + 1) / (z.market + 1)
    z["dispersion"] = z.groupby("date").drift.transform("std")
    z["weekday"] = z.date.dt.weekday
    return z.sort_values(["date", "code"]).reset_index(drop=True)


def load(folder, cutoff=None, active_only=True, end="2026-01-01"):
    verify(folder)
    daily = {}
    for s in CODES:
        x = pd.read_parquet(
            folder / (s + ".parquet"),
            columns=["timestamp", "close", "volume", "symbol"],
        )
        if not x.symbol.eq(s).all():
            raise ValueError(s)
        if cutoff is not None:
            x = x.loc[x.timestamp <= cutoff]
        daily[s] = make_daily(x, active_only, end=end)
    return panel(daily)
