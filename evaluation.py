"""Offline research challengers and paired inference."""

import numpy as np
import pandas as pd
from scipy.stats import norm

from simulation import COST
from strategies import select


def challengers(p, sectors, plan):
    # All price signals stop before the signal month.
    trailing = p.iloc[:-1].tail(13)
    returns = trailing.pct_change(fill_method=None).iloc[1:]
    stocks = returns.drop(columns="SPY")
    defensive = trailing.SPY.iloc[-1] < trailing.SPY.tail(10).mean()
    rows = []
    for name, score in [("low_vol", -stocks.std()), ("reversal", -stocks.iloc[-1])]:
        rows.extend((name, s, 100000) for s in select(score, sectors))
    w = plan[plan.sleeve == "ensemble"].set_index("symbol").cents
    vol = float((stocks[w.index] @ (w / 2000000)).std() * np.sqrt(12))
    if not np.isfinite(vol):
        raise ValueError("Unknown portfolio volatility")
    exposure = min(0.5 if defensive else 1.0, 0.12 / max(vol, 1e-12))
    rows.extend(("adaptive", s, int(c * exposure)) for s, c in w.items())
    return pd.DataFrame(rows, columns=plan.columns), {
        "regime": "defensive" if defensive else "normal",
        "trailing_vol": vol,
        "exposure": exposure,
    }


def cash_step(w, rel, old):
    if not w.index.equals(rel.index) or w.sum() > 1.00000001 or (w < 0).any():
        raise ValueError("Invalid cash allocation")
    traded = w.sub(old, fill_value=0).abs().sum()
    end = w * rel
    value = 1 - w.sum() + end.sum()
    return value * (1 - COST * traded) - 1, end / value if value else pd.Series(
        dtype=float
    )


def inference(net):
    """Newey-West intercept and active mean. Holm across both families."""
    n = len(net)
    if n < 12 or not np.isfinite(net).all().all() or net.SPY.nunique() < 2:
        raise ValueError("Need 12+ complete paired periods and varying benchmark")
    rows = []
    for s in net.columns.drop("SPY"):
        for label in ("alpha", "active_mean"):
            X = np.ones((n, 1))
            y = (net[s] - net.SPY).to_numpy()
            if label == "alpha":
                X = np.column_stack([X, net.SPY])
                y = net[s].to_numpy()
            inv = np.linalg.inv(X.T @ X)
            coef = inv @ X.T @ y
            scores = X * (y - X @ coef)[:, None]
            meat = scores.T @ scores
            for k in range(1, 4):
                cross = scores[k:].T @ scores[:-k]
                meat += (1 - k / 4) * (cross + cross.T)
            se = 12 * np.sqrt(max(0.0, (inv @ meat @ inv)[0, 0] * n / (n - X.shape[1])))
            est = 12 * coef[0]
            rows.append(
                {
                    "strategy": s,
                    "test": label,
                    "annual": est,
                    "lower": est - 1.96 * se,
                    "upper": est + 1.96 * se,
                    "p": 2 * norm.sf(abs(est / se)) if se > 1e-12 else 1.0,
                }
            )
    out = pd.DataFrame(rows).sort_values("p")
    out["holm_p"] = (out.p * np.arange(len(out), 0, -1)).cummax().clip(upper=1)
    return out
