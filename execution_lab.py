"""Offline five-session buy execution benchmark. No broker calls."""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


def evaluate(data):
    dates = pd.to_datetime(data.date)
    values = data[["volume", "vwap", "close"]].to_numpy(float)
    if (
        len(data) < 101
        or not dates.is_monotonic_increasing
        or dates.duplicated().any()
        or not np.isfinite(values).all()
        or (values <= 0).any()
    ):
        raise ValueError("Invalid daily bars")
    rng = np.random.default_rng(42)
    q = defaultdict(float)
    blocks = list(range(1, len(data) - 4, 5))
    cut = len(blocks) * 7 // 10

    def episode(i, policy, train=False):
        left = 5
        arrival = values[i - 1, 2]
        total = 0.0

        def state(j):
            volume, vwap, close = values[i + j - 1]
            return (j, left, close > vwap, volume > 5e7)

        for j in range(5):
            s = state(j)
            actions = [left] if j == 4 else list(range(min(2, left) + 1))
            if policy == "immediate":
                a = left
            elif policy == "equal":
                a = 1
            elif train and rng.random() < 0.25:
                a = int(rng.choice(actions))
            else:
                a = min(actions, key=lambda k: q[s, k])
            volume, vwap, _ = values[i + j]
            # $20k hypothetical order. One bp half spread plus square-root impact.
            cost = (
                a
                / 5
                * (
                    (vwap / arrival - 1) * 10000
                    + 1
                    + 100 * np.sqrt(4000 * a / (arrival * volume))
                )
            )
            total += cost
            left -= a
            if train:
                future = (
                    0
                    if j == 4
                    else min(
                        q[state(j + 1), k]
                        for k in ([left] if j == 3 else range(min(2, left) + 1))
                    )
                )
                q[s, a] += 0.05 * (cost + future - q[s, a])
        if left:
            raise ValueError("Unfilled order")
        return total

    for _ in range(50):
        for i in rng.permutation(blocks[:cut]):
            episode(i, "learned", True)
    return pd.DataFrame(
        [
            {
                "start": str(dates.iloc[i].date()),
                **{k: episode(i, k) for k in ("learned", "equal", "immediate")},
            }
            for i in blocks[cut:]
        ]
    )


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    path = folder / "daily/SPY.csv"
    if not path.exists():
        from discovery import bars
        from execution import Alpaca

        rows = bars(
            folder / "lab/cache",
            Alpaca(),
            ["SPY"],
            "2023-02-01",
            "2026-08-31",
            "1Day",
            "raw",
        )["SPY"]
        path.parent.mkdir(exist_ok=True)
        pd.DataFrame([(b["t"][:10], b["v"], b["vw"], b["c"]) for b in rows]).to_csv(
            path, mode="x", index=False, header=False
        )
    result = evaluate(
        pd.read_csv(
            folder / "daily/SPY.csv",
            header=None,
            names=["date", "volume", "vwap", "close"],
        )
    )
    (folder / "lab").mkdir(exist_ok=True)
    result.to_csv(folder / "lab/execution.csv", index=False)
    print(
        "Mean simulated buy shortfall (bps), lower is better",
        result.mean(numeric_only=True),
    )
