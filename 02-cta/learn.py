"""One deliberately small, walk-forward regression on futures term structure and flow."""
import numpy as np
import pandas as pd

from run_v2 import balance, signal
from engine import allocate, simulate

FEATURES = ("trend5", "trend20", "trend120", "curve20", "curve_change",
            "oi_growth", "oi_concentration", "activity", "vol_ratio", "trend_x_oi")
NO_FLOW = ("oi_growth", "oi_concentration", "activity", "trend_x_oi")


def features(m, panel):
    r = pd.DataFrame(m.returns, index=m.days, columns=list(m.multipliers))
    daily = r.rolling(60).std().clip(lower=.005)
    def scaled(h):
        return r.rolling(h).sum() / (np.sqrt(h) * daily)
    aggregated = panel.groupby(["date", "root"]).agg(
        oi=("oi", "sum"), peak=("oi", "max"), volume=("volume", "sum"))

    def wide(col):
        x = aggregated[col].unstack().reindex_like(r)
        return x.div(np.where(x.index.year < 2020, 2, 1), axis=0)

    oi, volume = wide("oi"), wide("volume")
    growth = np.log(oi / oi.shift(20))
    raw = [scaled(5), scaled(20), scaled(120), m.slope.rolling(20, min_periods=15).mean(),
           m.slope.rolling(5, min_periods=3).mean() - m.slope.rolling(60, min_periods=45).mean(),
           growth, (wide("peak") / oi).diff(20), volume.rolling(5).mean() / volume.rolling(60).mean(),
           r.rolling(10).std() / daily, scaled(20) * growth]
    def normalize(x):
        ranks = x.rank(axis=1, method="average")
        return ranks.sub(ranks.mean(axis=1), axis=0).div(
            ranks.std(axis=1, ddof=0).replace(0, np.nan), axis=0).fillna(0).to_numpy()
    return np.stack([normalize(x) for x in raw], axis=-1), daily.to_numpy()


def mark_targets(m, daily, decisions):
    """Labels only. The contract is fixed at the decision; missing opens stay missing."""
    y = np.full((len(decisions), len(m.multipliers)), np.nan)
    for i, t in enumerate(decisions):
        if t + 6 >= len(m.days):
            continue
        for j, c in enumerate(m.leaders[t]):
            a, b = m.quotes[t+1][c].open, m.quotes[t+6][c].open
            if a > 0 and b > 0:
                y[i, j] = (b / a - 1) / (np.sqrt(5) * daily[t, j])
    avg = pd.DataFrame(y).mean(axis=1).to_numpy()
    return y - avg[:, None]


def predict(x, y, dates, use_flow=True):
    """Every training row has observable exit quotes by decision time."""
    scores = np.full(y.shape, np.nan)
    rows = []
    include = np.array([use_flow or name not in NO_FLOW for name in FEATURES])
    for i, t in enumerate(dates):
        eligible = np.flatnonzero((dates + 6 <= t) & np.isfinite(y).any(axis=1))[-150:]
        if len(eligible) < 100:
            continue
        if dates[eligible[-1]] + 6 > t:
            raise ValueError("Future training label")
        z, labels = x[eligible], y[eligible]
        valid = np.isfinite(labels)
        design = z[valid][:, include]
        penalty = .1 * len(design) * np.eye(design.shape[1])
        beta = np.linalg.solve(design.T @ design + penalty, design.T @ labels[valid])
        scores[i] = x[i][:, include] @ beta
        rows.append([t, dates[eligible[-1]] + 6, len(eligible), len(design), *beta])
    cols = ["t", "last_exit", "batches", "rows", *np.asarray(FEATURES)[include]]
    return scores, pd.DataFrame(rows, columns=cols)


def block_bounds(frame, block=4):
    """Resample whole cross-sections together in blocks of consecutive decisions."""
    n = len(frame)
    starts = np.random.default_rng(53).integers(0, n, (3000, int(np.ceil(n/block))))
    idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(len(starts), -1)[:, :n]
    def sample(name):
        return frame[name].to_numpy()[idx]
    accuracy = sample("correct").sum(axis=1) / sample("active").sum(axis=1)
    corr = np.nanmean(sample("rank_ic"), axis=1)
    lo, hi = np.quantile(accuracy, [.025, .975])
    a, b = np.quantile(corr, [.025, .975])
    return dict(hit_lo=lo, hit_hi=hi, ic_lo=a, ic_hi=b)


def diagnostics(value, y, dates, label, m):
    """Date-level rank correlation and hit rate of target positions."""
    x, z = pd.DataFrame(value), pd.DataFrame(y)
    x, z = x.where(z.notna()), z.where(x.notna())
    corr = x.rank(axis=1).corrwith(z.rank(axis=1), axis=1)
    centered = x.rank(axis=1, pct=True)
    top = z.where(centered.gt(.75)).mean(axis=1)
    bottom = z.where(centered.le(.25)).mean(axis=1)
    active = np.zeros_like(y, dtype=bool)
    correct = np.zeros_like(y, dtype=bool)
    for i, t in enumerate(dates):
        w = balance(value[i], m.returns[t-59:t+1])
        active[i] = np.isfinite(y[i]) & (w != 0) & (y[i] != 0)
        correct[i] = (w * y[i] > 0) & active[i]
    results = pd.DataFrame({"entry": m.days[np.minimum(dates+1, len(m.days)-1)],
                            "exit": m.days[np.minimum(dates+6, len(m.days)-1)], "rank_ic": corr,
                            "active": active.sum(axis=1), "correct": correct.sum(axis=1),
                            "top": top, "bottom": bottom})
    rows = []
    windows = [("forward", 2019, 2025), ("extension", 2026, 2026)]
    windows.extend((str(year), year, year) for year in range(2019, 2026))
    for key, start, end in windows:
        s = results.loc[results.entry.dt.year.ge(start) & results.exit.dt.year.le(end)
                        & results.active.gt(0)]
        n = s.active.sum()
        if not n:
            raise ValueError(f"No predictions: {label}, {key}")
        rows.append(dict(model=label, window=key, cuts=len(s), n=n, correct=s.correct.sum(),
                         hit_rate=s.correct.sum()/n, rank_ic=s.rank_ic.mean(),
                         positive_ic=s.rank_ic.gt(0).mean(), **block_bounds(s),
                         top_target=s.top.mean(), bottom_target=s.bottom.mean()))
    return rows


def screened_target(row, history, keep, filter_low=True):
    """After removing any group, exclude a quarter of remaining names, rounded half up."""
    allowed = np.flatnonzero(keep)
    scores = np.zeros_like(row)
    if filter_low:
        ranked = np.where(np.isfinite(row), row, -np.inf)
        order = allowed[np.argsort(ranked[allowed], kind="stable")]
        allowed = order[int(len(order) / 4 + .5):]
        allowed = allowed[np.isfinite(row[allowed])]
    scores[allowed] = 1.
    return allocate(scores, history)


def fit_and_replay(m, data):
    x, daily = features(m, data)
    dates = np.arange(m.days.searchsorted("2016"), len(m.days), 5)
    y = mark_targets(m, daily, dates)
    scores, fits = predict(x[dates], y, dates)
    stripped, _ = predict(x[dates], y, dates, use_flow=False)
    values = {"ridge": scores, "no_flow": stripped, "relative": signal(m.slope)[dates]}
    evaluations = []
    for key, value in values.items():
        evaluations.extend(diagnostics(value, y, dates, key, m))

    def replay(scores, **opts):
        by_date = dict(zip(dates, scores))
        def weight(t, history):
            return balance(by_date[t], history)
        return simulate(m, weights_at=weight, audit=True, finish="2026-11-30", **opts)

    samples = {"ridge": replay(scores), "no_flow": replay(stripped),
               "ridge_lag2": replay(scores, lag=2), "ridge_4": replay(scores, fee_bp=4),
               "ridge_8": replay(scores, fee_bp=8)}
    # Post-diagnostic exploration: remove the bottom quartile from the constant-long sleeve.
    full = signal(m.slope)
    def screened(t, history):
        return screened_target(full[t], history, np.ones(full.shape[1], dtype=bool))
    for key, options in [("screen", {}), ("screen_lag2", {"lag": 2}), ("screen_4", {"fee_bp": 4})]:
        samples[key] = simulate(m, weights_at=screened, audit=True, finish="2026-11-30", **options)
    fits["year"] = m.days[fits.t].year
    fits["label_age"] = fits.t - fits.last_exit
    audit = fits.groupby("year").agg({"label_age":"min", "batches":"min", "rows":"min",
                                     **{k:"mean" for k in FEATURES}})
    return samples, pd.DataFrame(evaluations), audit.reset_index()
