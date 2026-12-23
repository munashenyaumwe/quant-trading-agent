"""Offline paper order staging only. No network calls."""

import pandas as pd
import numpy as np
from agent import features


def stage(returns, cash, positions, pending):
    if pending or positions or not np.isfinite(cash) or cash < 20000:
        raise ValueError("Requires a fresh simulated account with $20,000 available")
    r = returns.tail(13)
    if (
        len(r) != 13
        or r.shape[1] <= 20
        or not r.columns.is_unique
        or not r.index.equals(pd.period_range(r.index[0], periods=13, freq="M"))
        or not np.isfinite(r.values).all()
        or (r <= -1).any().any()
    ):
        raise ValueError("Invalid monthly universe")
    scores = features(r)[-1, :, 2]
    return [
        {
            "symbol": r.columns[i],
            "side": "buy",
            "notional": 1000,
            "client_order_id": f"poc-{r.index[-1]}-{r.columns[i]}",
        }
        for i in np.argsort(-scores, kind="stable")[:20]
    ]


class MockPaper:
    def __init__(self):
        self.cash = 20000
        self.positions = {}
        self.ids = set()

    def fill(self, order, price):
        key = order["client_order_id"]
        if key in self.ids:
            raise ValueError("duplicate order")
        amount = order["notional"]
        if (
            not np.isfinite(price)
            or price <= 0
            or order["side"] != "buy"
            or not 0 < amount <= min(1000, self.cash)
        ):
            raise ValueError("invalid simulated trade")
        sym = order["symbol"]
        self.positions[sym] = self.positions.get(sym, 0) + amount / price
        self.cash -= amount
        self.ids.add(key)
