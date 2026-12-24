"""Point-in-time research, model evaluation and constrained allocation."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from simulation import stress, COST
from agent import features, validate, weights


def snapshots(facts, names, month):
    f = facts.copy()
    f["available"] = pd.to_datetime(f.available, utc=True)
    cutoff = month.start_time.tz_localize("UTC")
    f = f[(f.available < cutoff) & (f.available >= cutoff - pd.Timedelta(days=180))]
    f = (
        f.sort_values("available")
        .drop_duplicates("symbol", keep="last")
        .set_index("symbol")
        .reindex(names)
    )
    if (
        f.isna().any().any()
        or not np.isfinite(f[["earnings_yield", "roe", "leverage"]]).all().all()
    ):
        raise ValueError("Incomplete, stale or invalid fundamentals")
    return f


def forecast(x, r, t, horizon=2):
    # Signal at t uses only information through t-1.
    if horizon not in (1, 2) or t < 72 + horizon:
        raise ValueError("Invalid training horizon")
    a = x[t - 60 - horizon : t - horizon].reshape(-1, x.shape[-1])
    y = r[t - 60 : t]
    b = (y - y.mean(axis=1, keepdims=True)).ravel()
    if horizon == 1:
        _, ridge = weights(x, r, t)
    else:
        ridge = x[t] @ np.linalg.solve(a.T @ a + 10 * np.eye(a.shape[1]), a.T @ b)
    params = dict(
        n_estimators=40, max_depth=3, learning_rate=0.05, n_jobs=1, random_state=42
    )
    raw = {"ridge": ridge}
    for name, model in [
        ("lightgbm", LGBMRegressor(**params, verbosity=-1)),
        ("xgboost", XGBRegressor(**params)),
    ]:
        model.fit(a, b)
        raw[name] = (
            model.booster_.predict(x[t], num_threads=1)
            if name == "lightgbm"
            else model.predict(x[t])
        )
    return pd.DataFrame(raw)


def select(score, sector):
    chosen = []
    for s in score.sort_values(ascending=False, kind="stable").index:
        if sum(sector[k] == sector[s] for k in chosen) < 5:
            chosen.append(s)
        if len(chosen) == 20:
            return chosen
    raise ValueError("Insufficient sector diversity")


def optimize(history, score, sector):
    cov = LedoitWolf().fit(history).covariance_
    groups = pd.get_dummies(sector, dtype=float).values.T
    obj = lambda w: float(w @ cov @ w - 0.001 * w @ score.values)
    fit = minimize(
        obj,
        np.ones(20) / 20,
        method="SLSQP",
        bounds=[(0.02, 0.08)] * 20,
        constraints=[
            dict(type="eq", fun=lambda w: w.sum() - 1),
            dict(type="ineq", fun=lambda w: 0.25 - groups @ w),
        ],
        tol=1e-10,
    )
    if not fit.success or (groups @ fit.x > 0.250001).any():
        raise ValueError("Allocation infeasible")
    return fit.x


def build(prices, facts, universe=None, *, diagnostics=True):
    if (prices <= 0).any().any() or not prices.columns.is_unique:
        raise ValueError("Invalid prices")
    r = prices.pct_change(fill_method=None).iloc[1:]
    market = r.pop("SPY")
    if len(r) < 87 or r.shape[1] <= 20:
        raise ValueError("Need 88 monthly prices and 21 stocks plus SPY")
    all_returns = r
    if universe is None:
        validate(prices.pct_change(fill_method=None).iloc[1:])
        sectors = snapshots(facts, r.columns, r.index[-1]).sector
        eligible = r.columns
    else:
        sectors = universe.set_index("symbol").sector.reindex(r.columns)
        if (
            sectors.isna().any()
            or not np.isfinite(r.tail(13)).all().all()
            or not np.isfinite(market).all()
        ):
            raise ValueError("Invalid dynamic panel")
        eligible = r.columns.intersection(facts.symbol)
        r = r.tail(87).dropna(axis=1)
        validate(r)
    f = snapshots(facts, eligible, r.index[-1])
    x = features(r)
    t = len(r) - 1
    ic = []
    for i in range(max(74, t - 13), t - 1) if diagnostics else []:
        pred = forecast(x, r.values, i).rank(pct=True)
        ic.append(pred.corrwith(pd.Series(r.values[i + 2]).rank()))
    ic = pd.DataFrame(ic)
    if diagnostics and not np.isfinite(ic.values).all():
        raise ValueError("Degenerate forecast")
    scores = forecast(x, r.values, t).rank(pct=True)
    scores.index = r.columns
    scores["ml"] = scores.mean(axis=1)
    scores = scores.reindex(all_returns.columns)
    scores["momentum"] = (1 + all_returns.iloc[-12:-1]).prod().rank(pct=True)
    scores["factor"] = (
        f.earnings_yield.rank(pct=True)
        + f.roe.rank(pct=True)
        + (-f.leverage).rank(pct=True)
        + scores.momentum
    ) / 4
    scores["ensemble"] = scores[["ml", "momentum", "factor"]].mean(axis=1, skipna=False)
    rows = []
    risks = {}
    for name in ["momentum", "ml", "factor", "ensemble", "SPY"]:
        if name == "SPY":
            names = ["SPY"]
            w = np.ones(1)
            ret = market.tail(60).to_numpy(copy=True)
            ret[0] = (1 + ret[0]) * (1 - COST) - 1
        else:
            names = select(scores[name].dropna(), sectors)
            hist = all_returns[names].iloc[-61:-1]
            if universe is not None:
                gaps = np.flatnonzero(hist.isna().any(axis=1))
                if len(gaps):
                    hist = hist.iloc[gaps[-1] + 1 :]
                if len(hist) < 12:
                    raise ValueError("Insufficient stress data")
            w = (
                optimize(hist, scores.loc[names, name], f.sector[names])
                if name == "ensemble"
                else np.ones(20) / 20
            )
            ret = []
        if diagnostics:
            risks[name] = stress(ret)

        cents = np.floor(w * 2000000).astype(int)
        for j in np.argsort(w * 2000000 - cents)[::-1][: 2000000 - int(cents.sum())]:
            cents[j] += 1
        rows.extend((name, k, int(c)) for k, c in zip(names, cents))
    report = dict(
        month=str(r.index[-1]),
        risk=risks,
        simulation="forward-v2, SPY buy and hold, 10bps per dollar traded, circular 3-month blocks, 10000 paths x 60 months",
        coverage={k: int(scores[k].count()) for k in scores},
        target_offset_months=2,
        ic_months=len(ic),
        rank_ic=ic.mean().to_dict(),
        alerts=[k + " negative recent IC" for k in ic if ic[k].tail(3).mean() < 0],
    )
    return pd.DataFrame(rows, columns=["sleeve", "symbol", "cents"]), scores, report
