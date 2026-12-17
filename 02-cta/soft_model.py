"""Risk-budget preserving within-group curve tilt for the SHFE long sleeve."""

import numpy as np

from data_v2 import ALL
from learn import screened_target
from run_v2 import MASKS


def tilt(values):
    """Tied ranks receive the mean multiplier. Missing observations rank last."""
    scores = np.where(np.isfinite(values), values, -np.inf)
    if len(scores) < 2:
        return np.ones(len(scores))
    less = (scores[:, None] > scores[None, :]).sum(axis=1)
    tied = (scores[:, None] == scores[None, :]).sum(axis=1)
    return 0.5 + (less + 0.5 * (tied - 1)) / (len(scores) - 1)


def soft_target(scores, history, keep=None):
    """Preserve each group's base budget before lot rounding and operational limits."""
    if keep is None:
        keep = np.ones(len(ALL), dtype=bool)
    base = screened_target(scores, history, keep, False)
    target = np.zeros_like(base)
    for members in MASKS.values():
        group = members & keep
        if not group.any():
            continue
        parts = base[group] * tilt(scores[group])
        if parts.sum() > 0:
            target[group] = base[group].sum() * parts / parts.sum()
    return target
