"""Offline validation of all published V2 tables, without downloading market data."""
from pathlib import Path

import numpy as np
import pandas as pd

from run_v2 import WINDOWS


def verify(root):
    checked = 0
    for tag in ("", "spread_", "learn_"):
        monthly = pd.read_csv(root / f"{tag}monthly.csv", parse_dates=["date"], index_col="date")
        metrics = pd.read_csv(root / f"{tag}metrics.csv")
        if monthly.index.has_duplicates or monthly.isna().any().any():
            raise ValueError("Month sequence has duplicate keys or gaps")
        for row in metrics.itertuples():
            a, b = WINDOWS[row.window]
            r = monthly[row.strategy].loc[a:b]
            net = (1 + r).prod()
            np.testing.assert_allclose([net-1, net**(12/len(r))-1, (r>0).mean()],
                                       [row.cumulative,row.cagr,row.month_win], atol=2e-7)
            checked += 1
    screened = pd.read_csv(root / "screen_checks.csv").set_index(["case","window"])
    lookup = metrics.set_index(["strategy","window"])
    paired = pd.read_csv(root / "screen_paired.csv").set_index(["strategy","window"])
    for case, suffix in (("full",""),("lag2","_lag2"),("fee4","_4")):
        for window in ("forward","extension","combined"):
            stress = screened.loc[(case,window)]
            for name in ("screen","long"):
                expected = lookup.loc[(name+suffix,window)]
                np.testing.assert_allclose(stress[name+"_return"], expected.cumulative, atol=1e-8)
            test = paired.loc[("screen"+suffix,window)]
            np.testing.assert_allclose([stress.daily_mean,stress.daily_lo,stress.daily_hi],
                                       [test.daily_mean,test.daily_low,test.daily_high], atol=1e-8)
    by_root = pd.read_csv(root / "attribution.csv")
    np.testing.assert_allclose(by_root.iloc[:,6:].sum(axis=1), by_root.cumulative, atol=1e-8)
    acc = pd.read_csv(root / "accuracy.csv")
    np.testing.assert_allclose(acc.correct / acc.n, acc.hit_rate, atol=1e-8)
    if (pd.read_csv(root / "coefficients.csv").label_age < 0).any():
        raise ValueError("Training overlap")
    errors = pd.read_csv(root / "ledger.csv")[["peak_pnl_error","peak_notional_error"]]
    if errors.max().max() > .0001:
        raise ValueError("Account mismatch")
    print(f"Verified {checked} strategy windows, paired controls, ledger and IC hit rates.")


if __name__ == "__main__":
    verify(Path("results_v2"))
