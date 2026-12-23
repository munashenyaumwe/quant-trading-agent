"""Run all strategies independently against monthly adjusted closing prices."""

from agent import *
from paper import MockPaper
import sys


def replay(prices):
    if not (prices > 0).all().all():
        raise ValueError("Invalid prices")
    r = prices.pct_change(fill_method=None).iloc[1:]
    log, _ = run(r)
    t = len(r) - 1
    targets, _ = weights(features(r), r.values, t)
    out = []
    for name, w in targets.items():
        broker = MockPaper()
        for symbol, weight in zip(r.columns, w):
            if weight == 0:
                continue
            order = dict(
                symbol=symbol,
                side="buy",
                client_order_id=f"{name}-{r.index[t]}-{symbol}",
                notional=min(broker.cash, 20000 * weight),
            )
            price = prices[symbol].iloc[-1]
            broker.fill(order, price)
            try:
                broker.fill(order, price)
            except ValueError as exc:
                assert "duplicate" in str(exc)
            else:
                raise AssertionError("duplicate")
            out.append([name, symbol, weight, broker.positions[symbol]])
        assert len(broker.positions) == (w > 0).sum()
        assert abs(broker.cash) < 1e-6
        assert (
            abs(
                sum(q * prices[k].iloc[-1] for k, q in broker.positions.items()) - 20000
            )
            < 1e-6
        )
        v = log.loc[log.strategy == name, "net"]
        equity = (1 + v).cumprod()
        print(
            name,
            len(broker.positions),
            len(v),
            round(equity.iloc[-1] ** (12 / len(v)) - 1, 4),
            round((equity / equity.cummax().clip(lower=1) - 1).min(), 4),
        )
    return pd.DataFrame(out, columns=["strategy", "symbol", "weight", "mock_qty"])


if __name__ == "__main__":
    p = pd.read_csv(sys.argv[1], index_col=0)
    p.index = pd.PeriodIndex(p.index, freq="M")
    replay(p).to_csv(sys.argv[2], index=False)
