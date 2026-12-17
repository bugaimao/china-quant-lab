"""Two-year out-of-fold probability recalibration. The original priority list is fixed."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from threadpoolctl import threadpool_limits

from features import load
from monitor import DIRECT, fit, model, prepare, queue, rank_slots


def logits(p):
    v = np.clip(np.asarray(p), 1e-10, 1 - 1e-10)
    return np.log(v / (1 - v)).reshape(-1, 1)


def recalibrate(history, probability):
    mapping = model().fit(logits(history.probability), history.event)
    scale = mapping[0].scale_[0]
    slope = mapping[-1].coef_[0, 0] / scale
    intercept = mapping[-1].intercept_[0] - slope * mapping[0].mean_[0]
    if slope <= 0:
        raise ValueError("Reversed priority")
    return mapping.predict_proba(logits(probability))[:, 1], slope, intercept


def forward(z):
    z = prepare(z)
    parts = []
    weights = []
    for year in range(2018, 2027):
        train = z[z.date.dt.year < year].dropna(subset=DIRECT)
        test = z[z.date.dt.year == year]
        if test.event.isna().any() or train.date.max() >= test.date.min():
            raise ValueError("Invalid historical fold")
        frame = queue(fit(train), test).copy()
        frame["event"] = test.event
        if year >= 2020:
            history = pd.concat(parts[-2:])
            frame["calibrated"], slope, intercept = recalibrate(
                history, frame.probability
            )
            if not frame.alert.equals(rank_slots(frame, frame.calibrated)):
                raise ValueError("Ranking changed")
            weights.append(
                {
                    "year": year,
                    "slope": slope,
                    "intercept": intercept,
                    "last_calibration_date": history.date.max(),
                }
            )
        parts.append(frame)
    return pd.concat(parts[2:]), pd.DataFrame(weights)


def measure(x):
    rows = []
    for name in ["probability", "calibrated"]:
        p = x[name]
        errors = p - x.event
        daily = errors.groupby(x.date).sum()
        high = p >= 0.6
        rows.append(
            {
                "method": name,
                "n": len(x),
                "hits": int(x.loc[x.alert, "event"].sum()),
                "mean_p": p.mean(),
                "rate": x.event.mean(),
                "brier": np.mean(errors**2),
                "day_count_mae": daily.abs().mean(),
                "day_count_rmse": np.sqrt((daily**2).mean()),
                "high_n": high.sum(),
                "high_mean": p[high].mean(),
                "high_actual": x.event[high].mean(),
            }
        )
    return pd.DataFrame(rows)


def uncertainty(x):
    loss = (x.calibrated - x.event) ** 2 - (x.probability - x.event) ** 2
    d = loss.groupby(x.date).sum().to_numpy()
    n = x.groupby("date").size().to_numpy()
    starts = np.random.default_rng(120).integers(
        len(d), size=(3000, (len(d) + 19) // 20)
    )
    idx = ((starts[:, :, None] + np.arange(20)) % len(d)).reshape(len(starts), -1)[
        :, : len(d)
    ]
    lo, hi = np.quantile(d[idx].sum(1) / n[idx].sum(1), [0.025, 0.975])
    return {"delta": d.sum() / n.sum(), "lo": lo, "hi": hi}


def save(x, weights, out):
    out.mkdir(exist_ok=True, parents=True)
    groups = {"full": x, "2020-2025": x[x.date.dt.year < 2026]}
    groups.update({str(y): g for y, g in x.groupby(x.date.dt.year)})
    report = pd.concat([measure(g).assign(window=name) for name, g in groups.items()])
    intervals = pd.DataFrame(
        [dict(window=name, **uncertainty(g)) for name, g in groups.items()]
    )
    for name, t in [
        ("recalibration", report),
        ("recalibration_delta", intervals),
        ("mapping", weights),
    ]:
        t.to_csv(out / f"{name}.csv", index=False, float_format="%.9f")
    print(report.to_string(index=False), intervals.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("results_v3"))
    args = p.parse_args()
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    with threadpool_limits(limits=2):
        panel = load(args.data, end="2026-08-01")
        x, weights = forward(panel)
        save(x, weights, args.out)
