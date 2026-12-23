"""Research only. Never import today's holdings into historical simulations."""

from pathlib import Path

import numpy as np
import pandas as pd

from simulation import COST, step, stress
from strategies import select


def momentum(prices, sectors):
    if (
        not prices.index.equals(
            pd.period_range(prices.index[0], periods=len(prices), freq="M")
        )
        or not prices.columns.is_unique
    ):
        raise ValueError("Invalid monthly panel")
    stocks = prices.drop(columns="SPY")
    rows = []
    prior = pd.Series(dtype=float)
    # Replicate build() at signal month t. Prepare in t+1, mark t+1 to t+2.
    for t in range(max(13, len(prices) - 62), len(prices) - 2):
        window = stocks.iloc[t - 13 : t + 1]
        valid = ((window > 0) & np.isfinite(window)).all()
        scores = (window.iloc[-2] / window.iloc[-13])[valid].rank(pct=True)
        names = select(scores, sectors)
        pair = prices.iloc[t + 1 : t + 3][names + ["SPY"]]
        if not np.isfinite(pair).all().all() or (pair <= 0).any().any():
            raise ValueError(
                "Missing realized price. Resolve corporate actions or delistings."
            )
        ratios = pair.iloc[1] / pair.iloc[0]
        net, prior = step(pd.Series(0.05, index=names), ratios.loc[names], prior)
        rows.append(
            {
                "signal": str(window.index[-1]),
                "entry": str(pair.index[0]),
                "end": str(pair.index[1]),
                "holdings": " ".join(names),
                "net": net,
                "spy": ratios.SPY * (1 if rows else 1 - COST) - 1,
            }
        )
    if not rows:
        raise ValueError("No evaluation periods")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    root = Path("runtime")
    prices = pd.read_csv(root / "prices.csv", index_col=0)
    prices.index = pd.PeriodIndex(prices.index, freq="M")
    sectors = (
        pd.read_csv(root / "universe.csv", keep_default_na=False)
        .set_index("symbol")
        .sector
    )
    results = momentum(prices, sectors)
    results.to_csv(root / "momentum_proxy.csv", index=False)
    print(
        "Research only. Current survivors and sectors. No historical membership or delisting reconstruction."
    )
    for column in ["net", "spy"]:
        print(column, stress(results[column]))
