"""Exploratory lab. Inputs are local snapshots. No order interface."""

import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRanker
from scipy.stats import kurtosis, norm, skew
from sklearn.linear_model import ElasticNet

from alpha_data import panel
from evaluation import inference
from historical import outcome
from strategies import optimize, select


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def predict(history, t, x, holdout=None):
    # Historical outcome at s+2 must have closed before t.
    known = [v for s, v in history.items() if s + 2 < t]
    tuning = [v for s, v in history.items() if s + 2 < min(t, holdout or t)]
    if len(known) < 14:
        return {}, []

    def fit(sample, test, kind, h):
        X = np.vstack([a for a, b in sample])
        y = np.concatenate([b for a, b in sample])
        if kind == "elastic":
            return (
                ElasticNet(alpha=h, l1_ratio=0.5, max_iter=3000).fit(X, y).predict(test)
            )
        model = LGBMRanker(
            n_estimators=20, num_leaves=h, random_state=42, n_jobs=1, verbosity=-1
        )
        model.fit(X, np.floor(y * 4).astype(int), group=[len(a) for a, b in sample])
        return model.booster_.predict(test)

    preds = {}
    log = []
    for kind, grid in [("elastic", [0.002, 0.02]), ("ranker", [4, 8])]:

        def validate(h, kind=kind):
            ic = []
            for i in range(len(tuning) - 4, len(tuning)):
                a, b = tuning[i]
                pred = fit(tuning[: i - 2], a, kind, h)
                ic.append(
                    pd.Series(pred).rank().corr(pd.Series(b)) if np.ptp(pred) > 0 else 0
                )
            return float(np.mean(ic))

        scores = [validate(h) for h in grid]
        best = grid[np.argmax(scores)]
        log.append([str(t), kind, best, max(scores), len(known)])
        preds[kind] = pd.Series(fit(known, x.to_numpy(), kind, best), index=x.index)
    return preds, log


def diagnostics(active):
    # CSCV across six contiguous blocks. Descriptive, not independent evidence.
    m = active.shape[1]
    blocks = np.array_split(np.arange(len(active)), 6)
    ranks = []
    for comb in combinations(range(6), 3):
        train = np.concatenate([blocks[i] for i in comb])
        test = np.setdiff1d(np.arange(len(active)), train)

        def sr(idx):
            f = active.iloc[idx]
            return f.mean() / f.std().replace(0, np.nan)

        winner = sr(train).idxmax()
        ranks.append(sr(test).rank()[winner] / (m + 1))
    s = active.mean() / active.std()
    threshold = s.std() * (
        (1 - 0.57721566) * norm.ppf(1 - 1 / m)
        + 0.57721566 * norm.ppf(1 - 1 / (m * np.e))
    )
    denom = 1 - skew(active) * s + (kurtosis(active, fisher=False) - 1) * s**2 / 4
    dsr = norm.cdf((s - threshold) * np.sqrt(len(active) - 1) / np.sqrt(denom))
    if not np.isfinite(ranks).all() or not np.isfinite(dsr).all():
        raise ValueError("Degenerate trials")
    return pd.DataFrame(
        {
            "monthly_active_sharpe": s,
            "deflated_probability": dsr,
            "family_pbo": np.mean(np.array(ranks) <= 0.5),
        }
    )


def weights(score, sector, old, mode):
    if mode == "neutral":
        # Match the eligible equal-weight universe sector mix exactly.
        mix = sector.value_counts(normalize=True)
        if len(mix) > 20:
            raise ValueError("Too many sectors")
        counts = pd.Series(1, index=mix.index)
        while counts.sum() < 20:
            gap = (20 * mix - counts).where(counts < sector.value_counts(), -np.inf)
            counts.loc[gap.idxmax()] += 1
        return pd.concat(
            [
                pd.Series(mix[k] / n, index=score[sector == k].nlargest(n).index)
                for k, n in counts.items()
            ]
        )
    if mode == "buffer":
        score = score.rank(pct=True) + 0.10 * score.index.isin(old.index)
    if mode == "within":
        score = score.groupby(sector).rank(pct=True)
    names = score.nlargest(20).index if mode == "free" else select(score, sector)
    return pd.Series(0.05, index=names)


def exposures(net, path):
    f = pd.read_csv(path, index_col="month")
    f.index = pd.PeriodIndex(f.index, freq="M")
    f = f.loc[
        pd.PeriodIndex(net.index, freq="M") + 2,
        ["RF", "Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"],
    ]
    design = np.column_stack([np.ones(len(net)), f.iloc[:, 1:]])
    if not np.isfinite(f).all().all() or np.linalg.matrix_rank(design) != 7:
        raise ValueError("Invalid factor data")
    coeff = np.linalg.lstsq(design, net.to_numpy() - f[["RF"]].to_numpy(), rcond=None)[
        0
    ]
    return pd.DataFrame(
        coeff.T, index=net.columns, columns=["monthly_intercept", *f.columns[1:]]
    )


def run(folder):
    files = (
        [
            folder / k
            for k in [
                "audit.csv",
                "adjusted.csv",
                "exits.csv",
                "insiders.csv",
                "estimates.csv",
                "changes.csv",
                "factors.csv",
            ]
        ]
        + sorted((folder / "sec").glob("*.json"))
        + [
            Path(k + ".py")
            for k in [
                "alpha_lab",
                "alpha_data",
                "signals",
                "evaluation",
                "historical",
                "strategies",
                "simulation",
            ]
        ]
    )
    hashes = {str(p): digest(p) for p in files if p.exists()}
    dest = (
        folder
        / "studies"
        / hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:20]
    )
    if (dest / "complete.json").exists():
        print("Existing study", dest)
        print((dest / "summary.csv").read_text())
        return dest
    dest.mkdir(exist_ok=True, parents=True)
    print("Study", dest)
    p = pd.read_csv(folder / "adjusted.csv", index_col=0)
    p.index = pd.PeriodIndex(p.index, freq="M")
    if not p.index.equals(pd.period_range(p.index[0], p.index[-1], freq="M")):
        raise ValueError("Calendar")
    ex = pd.read_csv(folder / "exits.csv")
    if (
        ex.duplicated(["end", "symbol"]).any()
        or not np.isfinite(ex.total_return).all()
        or (ex.total_return < -1).any()
    ):
        raise ValueError("Invalid exits")
    exits = {(r.end, r.symbol): r.total_return for r in ex.itertuples()}
    data = dict(panel(folder, p))
    times = list(data)
    if len(times) < 36 or list(pd.period_range(times[0], times[-1], freq="M")) != times:
        raise ValueError("Need 36+ consecutive signals")
    all_x = pd.concat(data)
    all_x.to_csv(dest / "features.csv")
    all_x.count().to_csv(dest / "coverage.csv")
    features = sorted(set(all_x) - {"sector"})
    history = {}
    old = {}
    logs = []
    ic = []
    tuning = []
    picks = []
    corr = []
    for t, g in data.items():
        x = g.drop(columns="sector").reindex(columns=features)
        r = x.rank(pct=True).fillna(0.5)
        corr.append(r.corr())
        rel = outcome(p, t, x.index, exits)
        for h in [1, 3, 6, 12]:
            if t + 1 + h > p.index[-1]:
                continue
            y = rel.copy()
            for j in range(1, h):
                live = [
                    s
                    for s in x.index
                    if not any((str(t + 2 + k), s) in exits for k in range(j))
                ]
                y.loc[live] *= outcome(p, t + j, live, exits)
            for name, v in x.items():
                good = v.dropna()
                if len(good) >= 20 and good.nunique() > 1:
                    ic.append(
                        [
                            str(t),
                            h,
                            name,
                            len(good),
                            good.rank().corr(y[good.index].rank()),
                        ]
                    )
        scores, trace = predict(history, t, r, times[-12])
        tuning.extend(trace)
        history[t] = (r.to_numpy(), rel.rank(pct=True).to_numpy())
        quality = r[["roe", "cfo_assets", "income_assets"]].mean(axis=1)
        blend = (quality + r.earnings_yield + r.momentum + 1 - r.volatility) / 4
        scores.update(
            fcf=x.fcf_assets.dropna(),
            quality=quality,
            value=r.earnings_yield,
            trend=r.momentum,
            blend=blend,
            buffer=blend,
            within=blend,
            free=blend,
            defensive=blend,
            optimized=blend,
            surprise=x.income_surprise.dropna(),
            neutral=blend,
            matched=quality.loc[x.fcf_assets.dropna().index],
        )
        spy = p.loc[: t - 1, "SPY"].tail(10)
        risk = spy.iloc[-1] < spy.mean()
        for name, score in scores.items():
            prev = old.get(name, pd.Series(dtype=float))
            if score.nunique() < 2:
                if name not in ("elastic", "ranker"):
                    raise ValueError("No ranking variation " + name)
                print("Flat prediction, holding cash", t, name)
                logs.append([str(t), name, 0.0, prev.sum(), risk])
                old[name] = pd.Series(dtype=float)
                continue
            w = weights(score, g.sector, prev, name)
            if name == "optimized":
                trailing = (
                    p.loc[: t - 1, w.index]
                    .tail(13)
                    .pct_change(fill_method=None)
                    .iloc[1:]
                )
                w[:] = optimize(trailing, score[w.index], g.sector[w.index])
            if name == "defensive" and risk:
                w *= 0.5
            if len(w) != 20:
                raise ValueError("Incomplete portfolio")
            turnover = w.sub(prev, fill_value=0).abs().sum()
            end = w * rel[w.index]
            gross = 1 - w.sum() + end.sum()
            old[name] = (end / gross).drop(
                [s for s in w.index if (str(t + 2), s) in exits]
            )
            logs.append([str(t), name, gross - 1, turnover, risk])
            for s in w.index:
                picks.append([str(t), name, s, g.sector[s], w[s], w[s] * (rel[s] - 1)])
        logs.append(
            [
                str(t),
                "SPY",
                outcome(p, t, ["SPY"], {})["SPY"] - 1,
                float(t == times[0]),
                risk,
            ]
        )
    pd.DataFrame(
        picks,
        columns=[
            "signal",
            "strategy",
            "symbol",
            "sector",
            "weight",
            "gross_contribution",
        ],
    ).to_csv(dest / "holdings.csv", index=False)
    pd.DataFrame(
        tuning, columns=["signal", "model", "parameter", "inner_ic", "training_months"]
    ).to_csv(dest / "selection.csv", index=False)
    pd.concat(corr).groupby(level=0).mean().to_csv(dest / "correlations.csv")
    d = pd.DataFrame(ic, columns=["signal", "months", "factor", "names", "ic"])
    d.to_csv(dest / "decay.csv", index=False)
    tests = []
    for (name, h), g in d.groupby(["factor", "months"]):
        v = g.set_index("signal").ic.reindex(
            [str(t) for t in times if t + 1 + h <= p.index[-1]]
        )
        if len(v) < 18 or v.isna().any() or v.std() == 0:
            continue
        z = (v - v.mean()).to_numpy()
        lag = max(3, h - 1)
        var = z @ z + 2 * sum(
            (1 - k / (lag + 1)) * (z[k:] @ z[:-k]) for k in range(1, lag + 1)
        )
        if var <= 0:
            continue
        stat = v.sum() / np.sqrt(var)
        tests.append([name, h, stat, 2 * norm.sf(abs(stat))])
    test = pd.DataFrame(tests, columns=["factor", "months", "hac_t", "p"]).sort_values(
        "p"
    )
    test["holm_p"] = (test.p * np.arange(len(test), 0, -1)).cummax().clip(upper=1)
    test.to_csv(dest / "factor_tests.csv", index=False)
    d.groupby(["factor", "months"]).ic.agg(["mean", "std", "count"]).to_csv(
        dest / "ic.csv"
    )
    f = pd.DataFrame(
        logs, columns=["signal", "strategy", "gross", "traded", "defensive"]
    )
    start = f.loc[f.strategy == "elastic", "signal"].min()
    # Rebase entry trading costs for all strategies on the common comparison date.
    common = f[f.signal >= start].copy()
    common.loc[
        (common.signal == start) & ((common.gross != 0) | (common.traded > 0)), "traded"
    ] = 1.0
    common.loc[
        (common.signal == start) & common.defensive & (common.strategy == "defensive"),
        "traded",
    ] = 0.5
    for bps in [10, 20, 30]:
        common[str(bps)] = (1 + common.gross) * (1 - bps / 10000 * common.traded) - 1
        f[str(bps)] = (1 + f.gross) * (1 - bps / 10000 * f.traded) - 1
    f.to_csv(dest / "returns.csv", index=False)
    f.groupby(["strategy", "defensive"])["10"].agg(["count", "mean", "std"]).to_csv(
        dest / "regimes.csv"
    )
    common.to_csv(dest / "common.csv", index=False)
    f = common
    net = f.pivot(index="signal", columns="strategy", values="10")
    if len(net) < 18 or not np.isfinite(net).all().all():
        raise ValueError("Incomplete comparison")
    if (folder / "factors.csv").exists():
        exposures(net, folder / "factors.csv").to_csv(dest / "exposures.csv")
    inference(net).to_csv(dest / "inference.csv", index=False)
    active = net.drop(columns="SPY").sub(net.SPY, axis=0)
    diagnostics(active).to_csv(dest / "selection_bias.csv")
    summary = pd.DataFrame(
        {
            "months": len(net),
            "development_cagr": (1 + net.iloc[:-12]).prod() ** (12 / (len(net) - 12))
            - 1,
            "net_cagr": (1 + net).prod() ** (12 / len(net)) - 1,
            "sharpe": net.mean() / net.std() * np.sqrt(12),
            "last12": (1 + net.tail(12)).prod() - 1,
            "stress_cagr": (
                1
                + f.pivot(index="signal", columns="strategy", values="30").loc[
                    net.index
                ]
            ).prod()
            ** (12 / len(net))
            - 1,
        }
    )
    print(summary.round(4))
    summary.to_csv(dest / "summary.csv")
    if hashes != {str(p): digest(p) for p in files if p.exists()}:
        raise ValueError("Inputs changed")
    with (dest / "complete.json").open("x") as file:
        json.dump(
            {
                "inputs": hashes,
                "promotion": False,
                "missing": [
                    k
                    for k in [
                        "changes.csv",
                        "insiders.csv",
                        "estimates.csv",
                        "factors.csv",
                    ]
                    if not (folder / k).exists()
                ],
            },
            file,
        )
    return dest


if __name__ == "__main__":
    run(Path(sys.argv[1]))
