"""Cross-check the daily settlement ledger using signed marked inventory and cash flows."""
import numpy as np
import pandas as pd

from engine import CAPITAL


def reconcile(market, positions, frame, fee_bp=2.):
    """Reconstruct P&L ignoring book_leg, using only end positions and raw quotes."""
    prev_inventory = {}
    prior_mark = 0.
    equity = CAPITAL
    records = []
    for date, row in frame.iterrows():
        t = market.days.get_loc(date)
        current = positions[date]
        mark = 0.
        turnover = 0.
        paid = 0.
        fills = 0
        for c in sorted(set(current) | set(prev_inventory)):
            q = market.quotes[t][c]
            mult = market.multipliers[q.root]
            end = current.get(c, 0)
            change = end - prev_inventory.get(c, 0)
            mark += mult * end * q.settle
            if change:
                fills += 1
                if not q.open > 0:
                    raise ValueError("Cash flow without valid open")
                traded = change * mult * q.open
                paid += traded
                turnover += abs(traded)
        # Futures are margined. This hypothetical signed cash-flow account is
        # used only for the accounting identity, not as actual collateral.
        net = mark - prior_mark - paid - fee_bp * turnover / 10000
        err = abs(net - row.net * equity)
        volume_err = abs(turnover - row.turnover * equity)
        if max(err, volume_err) > .0001:
            raise ArithmeticError(f"Independent ledger mismatch on {date}")
        records.append([date, err, volume_err, fills])
        prev_inventory = current
        prior_mark = mark
        equity += net
    x = pd.DataFrame(records, columns=["date","pnl_error_cny","notional_error_cny","fills"])
    return x.groupby(x.date.dt.year).agg(
        days=("date","size"), peak_pnl_error=("pnl_error_cny","max"),
        peak_notional_error=("notional_error_cny","max"), filled_contract_days=("fills","sum")
    ).rename_axis("year").reset_index()


def contributions(x, groups, windows):
    """Rebase contributions to each window's initial equity."""
    result = []
    for name, (a, b) in windows.items():
        s = x.loc[a:b]
        nav = (1 + s.net).cumprod()
        values = s[list(r for keys in groups.values() for r in keys)].mul(
            nav.shift(fill_value=1), axis=0).sum()
        if not np.isclose(values.sum(), nav.iloc[-1] - 1):
            raise ArithmeticError("Root-level attribution failed")
        by_group = {group: values[list(keys)].sum() for group, keys in groups.items()}
        result.append(dict(window=name, cumulative=nav.iloc[-1] - 1, **by_group, **values.to_dict()))
    return pd.DataFrame(result)
