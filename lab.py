"""Offline portfolio research. Never writes operational inputs."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation import inference
from historical import metrics, outcome, reconstruct
from simulation import step
from strategies import select


def factors(p, u):
    # Last row is the prior month. Require a balanced trailing history.
    r = p.pct_change(fill_method=None).iloc[1:]
    market = r.pop("SPY")
    sector = u.sector
    out = {
        "value": u.earnings_yield,
        "profitability": u.roe,
        "safety": -u.leverage,
        "liquidity": np.log(u.adv20),
        "small": -np.log(u.market_cap),
    }
    for k in (3, 6, 9, 11, 12, 18, 24):
        a = r.tail(k)
        trend = (1 + a).prod() - 1
        beta = a.sub(a.mean()).mul(
            market.tail(k) - market.tail(k).mean(), axis=0
        ).sum() / ((k - 1) * market.tail(k).var())
        out.update(
            {
                f"trend{k}": trend,
                f"relative{k}": trend - trend.groupby(sector).transform("mean"),
                f"lowvol{k}": -a.std(),
                f"downside{k}": -a.clip(upper=0).pow(2).mean().pow(0.5),
                f"lowbeta{k}": -beta,
                f"residual{k}": -a.sub(
                    pd.DataFrame(
                        np.outer(market.tail(k), beta), index=a.index, columns=a.columns
                    )
                ).std(),
                f"consistency{k}": (a > 0).mean(),
            }
        )
    frame = pd.DataFrame(out).reindex(u.index)
    if not np.isfinite(frame).all().all():
        raise ValueError("Invalid factor input")
    rank = frame.rank(pct=True)
    quality = (rank.profitability + rank.safety) / 2
    families = pd.DataFrame(
        {
            "quality": quality,
            "value": rank.value,
            "trend": rank.relative11,
            "risk": rank.lowvol12,
            "liquidity": rank.liquidity,
        }
    )
    # Fixed before measuring results. No model search.
    return (
        rank,
        families,
        ("weak" if p.SPY.iloc[-1] < p.SPY.tail(10).mean() else "strong")
        + ("_volatile" if market.tail(6).std() > market.std() else "_quiet"),
    )


def portfolio(score, sector, old, buffer):
    ranks = score.rank(ascending=False, method="first")
    retain = ranks.index.isin(old[old > 0].index) & (ranks <= 35)
    # Equal weights under a 25% sector cap. Incumbent priority minimizes replacements.
    names = select(-ranks + retain * (len(score) + 1 if buffer else 0), sector)
    return pd.Series(0.05, index=names)


def optimize(w, old, history, sector):
    from scipy.optimize import minimize
    from sklearn.covariance import LedoitWolf

    cov = (
        LedoitWolf()
        .fit(history[w.index].pct_change(fill_method=None).iloc[1:])
        .covariance_
    )
    prev = old.reindex(w.index, fill_value=0).to_numpy()
    groups = pd.get_dummies(sector.loc[w.index], dtype=float).values.T

    def objective(x):
        return 3 * x @ cov @ x + 0.001 * np.sqrt((x - prev) ** 2 + 1e-10).sum()

    fit = minimize(
        objective,
        w.values,
        method="SLSQP",
        bounds=[(0.02, 0.08)] * len(w),
        constraints=[
            {"type": "eq", "fun": lambda x: x.sum() - 1},
            {"type": "ineq", "fun": lambda x: 0.25 - groups @ x},
        ],
        options={"ftol": 1e-10, "maxiter": 300},
    )
    if (
        not fit.success
        or abs(fit.x.sum() - 1) > 1e-7
        or (groups @ fit.x > 0.2500001).any()
    ):
        raise ValueError("Allocation infeasible")
    return pd.Series(fit.x, index=w.index)


def run(folder, months=42):
    p = pd.read_csv(folder / "adjusted.csv", index_col=0)
    p.index = pd.PeriodIndex(p.index, freq="M")
    if (
        months < 12
        or len(p) < months + 27
        or not p.index.equals(pd.period_range(p.index[0], periods=len(p), freq="M"))
    ):
        raise ValueError("Invalid history")
    signals = p.index[-months - 2 : -2]
    screen = pd.read_csv(folder / "eligibility.csv")
    panel = reconstruct(folder, signals).merge(
        screen[["signal", "symbol", "adv20", "market_cap"]],
        on=["signal", "symbol"],
        validate="one_to_one",
    )
    exits = {}
    for e in pd.read_csv(folder / "exits.csv").itertuples():
        key = (e.end, e.symbol)
        if key in exits or not np.isfinite(e.total_return) or e.total_return < -1:
            raise ValueError("Invalid exit")
        exits[key] = e.total_return
    logs = []
    diagnostics = []
    positions = []
    prior = {}
    coverage = []
    for t in signals:
        pool = panel[panel.signal == str(t)].set_index("symbol").sort_index()
        u = pool[pool.status == "ok"]
        hist = p.loc[t - 25 : t - 1, [*u.index, "SPY"]]
        valid = ((hist > 0) & np.isfinite(hist)).all()
        if not valid.SPY:
            raise ValueError("Benchmark gap")
        u = u.loc[valid.reindex(u.index)]
        coverage.append((str(t), len(pool), len(u)))
        rank, family, state = factors(hist[[*u.index, "SPY"]], u)
        score = family[["quality", "value", "trend"]].mean(axis=1)
        options = {
            "blend": (score, False),
            "buffer": (score, True),
            "defensive": (
                (score + family.risk) / 2 if state.startswith("weak") else score,
                True,
            ),
        }
        for name in ("quality", "value", "trend"):
            options["omit_" + name] = (
                family[["quality", "value", "trend"]].drop(columns=name).mean(axis=1),
                True,
            )
        targets = {"SPY": pd.Series({"SPY": 1.0})}
        for name, (s, b) in options.items():
            targets[name] = portfolio(
                s, u.sector, prior.get(name, pd.Series(dtype=float)), b
            )
        targets["optimized"] = optimize(
            targets["buffer"],
            prior.get("optimized", pd.Series(dtype=float)),
            hist,
            u.sector,
        )
        realized = outcome(p, t, [*u.index, "SPY"], exits)
        y = realized.loc[u.index] - 1
        ic = rank.corrwith(y.rank())
        spread = (
            rank.gt(0.8).mul(y, axis=0).sum() / rank.gt(0.8).sum()
            - rank.le(0.2).mul(y, axis=0).sum() / rank.le(0.2).sum()
        )
        diagnostics.append(
            pd.DataFrame({"ic": ic, "spread": spread, "signal": str(t)})
            .rename_axis("feature")
            .reset_index()
        )
        for name, w in targets.items():
            old = prior.get(name, pd.Series(dtype=float))
            traded = w.sub(old, fill_value=0).abs().sum()
            rel = realized.loc[w.index]
            net, prior[name] = step(w, rel, old)
            gross = w @ rel
            logs.append(
                (str(t + 2), name, state, traded, net, gross * (1 - 0.002 * traded) - 1)
            )
            positions.extend((str(t), name, s, float(v)) for s, v in w.items())
    out = folder / "lab"
    out.mkdir(exist_ok=True)
    returns = pd.DataFrame(
        logs, columns=["end", "strategy", "regime", "traded", "net", "double_cost"]
    )
    diag = pd.concat(diagnostics)
    net = returns.pivot(index="end", columns="strategy", values="net")
    report = pd.DataFrame({s: metrics(net[s], net.SPY) for s in net}).T
    report["monthly_traded"] = returns.groupby("strategy").traded.mean()
    report["stress_cagr"] = returns.groupby("strategy").double_cost.apply(
        lambda a: (1 + a).prod() ** (12 / months) - 1
    )
    report["vs_buffer"] = report.cagr - report.loc["buffer", "cagr"]
    returns["active"] = returns.net - returns.end.map(net.SPY)
    for name, data in {
        "metrics": report.rename_axis("strategy").reset_index(),
        "monthly": returns,
        "regimes": returns.groupby(["strategy", "regime"])
        .active.agg(["size", "mean", "std"])
        .reset_index(),
        "inference": inference(net),
        "signals": diag,
        "summary": diag.groupby("feature")
        .agg(mean_ic=("ic", "mean"), n=("ic", "count"), spread=("spread", "mean"))
        .reset_index(),
        "positions": pd.DataFrame(
            positions, columns=["signal", "strategy", "symbol", "weight"]
        ),
        "coverage": pd.DataFrame(coverage, columns=["signal", "members", "usable"]),
    }.items():
        data.to_csv(out / (name + ".csv"), index=False)
    print("Exploratory only. No promotion.")
    print(report[["cagr", "sharpe", "monthly_traded", "stress_cagr"]].round(4))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--months", type=int, default=42)
    args = parser.parse_args()
    run(args.folder, args.months)
