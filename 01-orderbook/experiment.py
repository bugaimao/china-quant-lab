"""Benchmark short-horizon quote direction and the cost of a 15-second delay."""

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss, roc_auc_score
from threadpoolctl import threadpool_limits
from torch import nn

from quotes import FEATURES, WINDOW, load, split

SEED = 1729


class BookNet(nn.Module):
    """Valid convolutions reduce the time axis from 9 to 7, 3 and 1."""

    def __init__(self, mode="BookNet"):
        super().__init__()
        self.mode = mode
        self.temporal = nn.Sequential(
            nn.Conv1d(len(FEATURES), 24, 3),
            nn.SiLU(),
            nn.Conv1d(24, 24, 3, dilation=2),
            nn.SiLU(),
            nn.Conv1d(24, 24, 3),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(24 + len(FEATURES), 32), nn.SiLU(), nn.Linear(32, 3)
        )

    def forward(self, x):
        if self.mode == "Net-L1":
            x = x.clone()
            x[:, :, 7:13] = 0  # remove channels requiring levels 2 to 10
        elif self.mode == "Net-last":
            x = x[:, -1:].expand(-1, WINDOW, -1)
        history = self.temporal(x.transpose(1, 2)).squeeze(-1)
        return self.head(torch.cat([history, x[:, -1]], 1))


def batch(matrix, ends):
    return matrix[ends[:, None] + torch.arange(1 - WINDOW, 1)]


@torch.no_grad()
def predict(net, matrix, df):
    net.eval()
    batches = torch.from_numpy(df.i.to_numpy(copy=True)).split(4096)
    return torch.cat([net(batch(matrix, b)).softmax(1) for b in batches]).numpy()


def fit_net(matrix, train, validation, mode):
    torch.manual_seed(SEED)
    net = BookNet(mode)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    ends = torch.tensor(train.i.to_numpy())
    labels = torch.tensor(train.y.to_numpy(), dtype=torch.long)
    best, weights, history = np.inf, None, []
    for epoch in range(1, 7):
        net.train()
        for ids in torch.randperm(len(train)).split(1024):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(
                net(batch(matrix, ends[ids])), labels[ids]
            )
            loss.backward()
            opt.step()
        p = predict(net, matrix, validation)
        val = log_loss(
            validation.y,
            p.astype("float64") / p.astype("float64").sum(1, keepdims=True),
        )
        history.append({"epoch": epoch, "validation_loss": val})
        print(history[-1], flush=True)
        if val < best:
            best, weights = val, copy.deepcopy(net.state_dict())
    net.load_state_dict(weights)
    return net, pd.DataFrame(history)


def metrics(df, p):
    y = df.y.to_numpy()
    p = p.astype("float64")
    p /= p.sum(1, keepdims=True)
    pred = p.argmax(1)
    moving = y != 1
    return {
        "n": len(y),
        "loss": log_loss(y, p),
        "accuracy": np.mean(y == pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "moving_n": moving.sum(),
        "moving_auc": roc_auc_score(y[moving] == 2, (p[:, 2] - p[:, 0])[moving]),
    }


def markouts(df, score, threshold):
    signal = np.sign(score)
    selected = np.abs(score) >= threshold
    return {
        "signals": selected.sum(),
        "coverage": selected.mean(),
        "same_grid_bp": (signal * df.move)[selected].mean(),
        "paired_bp": (signal * df.move)[selected & df.delayed.notna()].mean(),
        "delayed_bp": (signal * df.delayed)[selected].mean(),
        "delayed_n": (selected & df.delayed.notna()).sum(),
        "cross_bp": df.cross[selected].mean(),
        "after_cross_bp": (signal * df.move - df.cross)[selected].mean(),
    }


def daily_loss_difference(df, p, q):
    # Paired trading dates keep correlated names and overlapping windows together.
    rows = np.arange(len(df))
    y = df.y.to_numpy()
    p = p.astype("float64")
    q = q.astype("float64")
    p /= p.sum(1, keepdims=True)
    q /= q.sum(1, keepdims=True)
    diff = np.log(np.maximum(q[rows, y], 1e-15)) - np.log(np.maximum(p[rows, y], 1e-15))
    daily = pd.Series(diff, index=df.day).groupby(level=0).mean()
    levels = daily.to_numpy()
    rng = np.random.default_rng(SEED)
    n = len(levels)
    starts = rng.integers(n, size=(3000, (n + 4) // 5))
    blocks = ((starts[:, :, None] + np.arange(5)) % n).reshape(len(starts), -1)[:, :n]
    lo, hi = np.quantile(levels[blocks].mean(1), [0.025, 0.975])
    return {
        "days": n,
        "mean": daily.mean(),
        "lo": lo,
        "hi": hi,
        "win_days": (levels < 0).sum(),
    }


def run(folder, out):
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True, exist_ok=True)
    x, eligible = load(folder)
    train, validation, test, transfer = split(eligible, SEED)
    groups = {"validation": validation, "test": test, "transfer": transfer}
    audit = []
    for key, frame in {"eligible": eligible, "fit": train, **groups}.items():
        audit.append(
            {
                "split": key,
                "n": len(frame),
                "symbols": frame.symbol.nunique(),
                "days": frame.day.nunique(),
                "first": str(frame.day.min().date()),
                "last": str(frame.day.max().date()),
                "stale_target": frame.stale_target.sum(),
                "down": (frame.y == 0).sum(),
                "flat": (frame.y == 1).sum(),
                "up": (frame.y == 2).sum(),
            }
        )
    pd.DataFrame(audit).to_csv(out / "sample.csv", index=False)
    moments = x[train.i].astype("float64")
    x -= moments.mean(0)
    x /= np.maximum(moments.std(0), 1e-6)
    np.clip(x, -8, 8, out=x)
    matrix = torch.from_numpy(x)
    probs = {key: {} for key in groups}
    histories = []
    for mode in ["BookNet", "Net-L1", "Net-last"]:
        net, history = fit_net(matrix, train, validation, mode)
        histories.append(history.assign(model=mode))
        for key, df in groups.items():
            probs[key][mode] = predict(net, matrix, df)
    pd.concat(histories).to_csv(out / "training.csv", index=False)

    for name, cols, model in [
        ("Imbalance", [0], LogisticRegression(max_iter=300)),
        ("Linear", list(range(len(FEATURES))), LogisticRegression(max_iter=300)),
        (
            "Tree-L1",
            list(range(7)) + [13],
            HistGradientBoostingClassifier(
                max_iter=80, max_leaf_nodes=15, early_stopping=False, random_state=SEED
            ),
        ),
        (
            "Tree-L10",
            list(range(len(FEATURES))),
            HistGradientBoostingClassifier(
                max_iter=80, max_leaf_nodes=15, early_stopping=False, random_state=SEED
            ),
        ),
    ]:
        print("fitting", name, flush=True)
        model.fit(x[train.i][:, cols], train.y)
        for key, df in groups.items():
            probs[key][name] = model.predict_proba(x[df.i][:, cols])
    prior = np.bincount(train.y) / len(train)
    for key, df in groups.items():
        probs[key]["Prior"] = np.tile(prior, (len(df), 1))

    records, costs, paired, per_stock = [], [], [], []
    for key, df in groups.items():
        for name, p in probs[key].items():
            records.append(dict(split=key, model=name, **metrics(df, p)))
            if key == "validation" or name == "Prior":
                continue
            v = probs["validation"][name]
            threshold = np.quantile(np.abs(v[:, 2] - v[:, 0]), 0.90)
            costs.append(
                dict(
                    split=key,
                    model=name,
                    threshold=threshold,
                    **markouts(df, p[:, 2] - p[:, 0], threshold),
                )
            )
            for symbol, ids in df.groupby("symbol").indices.items():
                per_stock.append(
                    dict(
                        symbol=symbol,
                        model=name,
                        split=key,
                        **metrics(df.iloc[ids], p[ids]),
                    )
                )
        if key != "validation":
            for a, b in [
                ("Tree-L10", "Tree-L1"),
                ("BookNet", "Tree-L10"),
                ("BookNet", "Linear"),
                ("BookNet", "Tree-L1"),
                ("BookNet", "Net-L1"),
                ("BookNet", "Net-last"),
            ]:
                paired.append(
                    dict(
                        split=key,
                        model=a,
                        baseline=b,
                        **daily_loss_difference(df, probs[key][a], probs[key][b]),
                    )
                )
    for name, rows in [
        ("metrics", records),
        ("costs", costs),
        ("daily", paired),
        ("stocks", per_stock),
    ]:
        table = pd.DataFrame(rows)
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.9f")
        print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=Path("data"), type=Path)
    parser.add_argument("--out", default=Path("results"), type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=3):
        run(args.data, args.out)
    from chart import plot

    plot(args.out)
