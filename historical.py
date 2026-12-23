"""Offline historical research. No broker or routing dependencies for execution."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from agent import features
from evaluation import cash_step, challengers, inference
from filings import extract
from simulation import step, stress
from strategies import build, forecast


def reconstruct(folder, signals):
    members = pd.read_csv(folder / "members.csv", keep_default_na=False)
    raw = pd.read_csv(folder / "raw.csv", index_col=0)
    if (
        raw.index.has_duplicates
        or (members[["symbol", "sector", "cik", "start"]] == "").any().any()
    ):
        raise ValueError("Invalid history")
    eligibility = folder / "eligibility.csv"
    screens = None
    if eligibility.exists():
        screen = pd.read_csv(eligibility, keep_default_na=False)
        if screen.duplicated(["signal", "symbol"]).any():
            raise ValueError("Duplicate eligibility")
        if "basis" in screen and (screen.basis == "activity_proxy").any():
            print("Trading activity proxy only. No archived broker flags.")
        screens = screen.set_index(["signal", "symbol"])
    rows = []
    for m in members.itertuples():
        path = folder / "sec" / f"{int(m.cik)}.json"
        payload = json.loads(path.read_bytes()) if path.exists() else None
        for signal in signals:
            cutoff = signal.start_time
            if pd.Timestamp(m.start) >= cutoff or (
                m.end and pd.Timestamp(m.end) < cutoff
            ):
                continue
            row = {
                "symbol": m.symbol,
                "cik": m.cik,
                "sector": m.sector,
                "signal": str(signal),
            }
            if screens is not None:
                snap = screens.loc[(str(signal), m.symbol), :]
                if (
                    pd.Timestamp(snap["asof"]).to_period("M") != signal - 1
                    or not np.isfinite([snap.close, snap.adv20, snap.market_cap]).all()
                ):
                    raise ValueError("Invalid eligibility vintage")
                if (
                    snap.close < 5
                    or snap.adv20 < 5e6
                    or snap.market_cap < 3e8
                    or snap.tradable != 1
                ):
                    rows.append(dict(row, status="ineligible"))
                    continue
            try:
                if payload is None:
                    raise ValueError("missing SEC")
                price = raw.at[str(signal - 1), m.symbol]
                if not np.isfinite(price) or price <= 0:
                    raise ValueError("missing raw close")
                f = extract(payload, m.symbol, m.sector, m.cik, signal, price)
                if (cutoff.date() - pd.Timestamp(f["available"]).date()).days > 180:
                    raise ValueError("stale")
                if not np.isfinite(
                    [f[k] for k in ("roe", "leverage", "earnings_yield")]
                ).all():
                    raise ValueError("invalid ratios")
                row.update(f, status="ok")
            except (KeyError, ValueError) as exc:
                row.update(status=str(exc))
            rows.append(row)
    panel = pd.DataFrame(rows)
    if (
        panel.empty
        or panel.duplicated(["signal", "symbol"]).any()
        or panel.duplicated(["signal", "cik"]).any()
    ):
        raise ValueError("Empty or ambiguous historical membership")
    return panel


def metrics(net, benchmark, rf=0.0):
    if len(net) < 2 or not np.isfinite([net, benchmark]).all() or (net < -1).any():
        raise ValueError("Invalid return series")
    wealth = np.cumprod(1 + net)
    excess = net - rf
    market = benchmark - rf
    vol = excess.std(ddof=1)
    downside = np.sqrt(np.mean(np.minimum(excess, 0) ** 2))
    beta = excess.cov(market) / market.var() if market.var() > 0 else np.nan
    active = net - benchmark
    return {
        "months": len(net),
        "cagr": wealth.iloc[-1] ** (12 / len(net)) - 1,
        "sharpe": np.sqrt(12) * excess.mean() / vol if vol else np.nan,
        "sortino": np.sqrt(12) * excess.mean() / downside if downside else np.nan,
        "max_drawdown": (wealth / wealth.cummax().clip(lower=1) - 1).min(),
        "beta": beta,
        "alpha": 12 * (excess.mean() - beta * market.mean()),
        "beat_fraction": (active > 0).mean(),
        "ending_multiple": wealth.iloc[-1],
    }


def outcome(prices, signal, symbols, exits):
    entry, exit_month = signal + 1, signal + 2
    start = prices.loc[entry, symbols]
    end = prices.loc[exit_month, symbols]
    ratio = end / start
    for symbol in symbols:
        if (str(exit_month), symbol) in exits:
            ratio.loc[symbol] = 1 + exits[str(exit_month), symbol]
    if (
        (start <= 0).any()
        or not np.isfinite(start).all()
        or not np.isfinite(ratio).all()
        or (ratio < 0).any()
    ):
        raise ValueError(
            f"Unresolved entry or exit at {signal} for {list(ratio.index[ratio.isna()])}"
        )
    return ratio


def backtest(prices, panel, signals, exits, extended=False):
    logs = []
    diagnostics = []
    holdings = []
    prior = {}
    for t in signals:
        u = panel[
            (panel.signal == str(t)) & (panel.status != "ineligible")
        ].sort_values("symbol")
        if set(u.symbol) - set(prices.columns):
            raise ValueError("Missing security history")
        p = prices.loc[:t, list(u.symbol) + ["SPY"]]
        p = p.loc[:, p.tail(14).notna().all()]
        f = u[u.status == "ok"][
            ["symbol", "sector", "roe", "earnings_yield", "leverage", "available"]
        ]
        plan, scores, _ = build(p, f, u, diagnostics=False)
        # Production predicts i+1. Compare a challenger predicting i+2 for delayed entry.
        r = (
            p.drop(columns="SPY")
            .tail(88)
            .dropna(axis=1)
            .pct_change(fill_method=None)
            .iloc[1:]
        )
        x = features(r)
        aligned = forecast(x, r.values, len(r) - 1, horizon=2)
        aligned.index = r.columns
        aligned = aligned.rank(pct=True)
        aligned["ml"] = aligned.mean(axis=1)
        actual = outcome(prices, t, r.columns, exits) - 1
        for label, preds in [
            ("original", scores.loc[r.columns, aligned.columns]),
            ("aligned", aligned),
        ]:
            for model in preds:
                pred = preds[model]
                diagnostics.append(
                    {
                        "signal": str(t),
                        "version": label,
                        "model": model,
                        "n": len(pred),
                        "ic": pred.rank().corr(actual.rank()),
                        "spread": actual[pred.rank(pct=True) > 0.8].mean()
                        - actual[pred.rank(pct=True) <= 0.2].mean(),
                    }
                )
        info = {}
        if extended:
            extra, info = challengers(p, u.set_index("symbol").sector, plan)
            plan = pd.concat([plan, extra], ignore_index=True)
        for name, g in plan.groupby("sleeve"):
            w = g.set_index("symbol").cents / 2000000
            relatives = outcome(prices, t, w.index, exits)
            old = prior.get(name, pd.Series(dtype=float))
            net, prior[name] = (cash_step if name == "adaptive" else step)(
                w, relatives, old
            )
            logs.append(
                {
                    "signal": str(t),
                    "entry": str(t + 1),
                    "end": str(t + 2),
                    "sleeve": name,
                    **(info if name == "adaptive" else {}),
                    "net": net,
                    "traded": w.sub(old, fill_value=0).abs().sum(),
                }
            )
        holdings.append(plan.assign(signal=str(t)))
    return pd.DataFrame(logs), pd.DataFrame(diagnostics), pd.concat(holdings)


def run(folder, months):
    p = pd.read_csv(folder / "adjusted.csv", index_col=0)
    p.index = pd.PeriodIndex(p.index, freq="M")
    if (
        months < 2
        or len(p) < months + 89
        or not p.index.equals(pd.period_range(p.index[0], periods=len(p), freq="M"))
    ):
        raise ValueError(
            "Need consecutive months, including 88 training closes and delayed entry"
        )
    signals = p.index[-months - 2 : -2]
    exits = {}
    if (folder / "exits.csv").exists():
        for e in pd.read_csv(folder / "exits.csv").itertuples():
            key = (e.end, e.symbol)
            if key in exits or not np.isfinite(e.total_return) or e.total_return < -1:
                raise ValueError("Invalid exit record")
            exits[key] = e.total_return
    if not (folder / "eligibility.csv").exists():
        print(
            "Membership-only proxy. Historical liquidity, cap and tradability unverified."
        )
    panel = reconstruct(folder, signals)
    panel.to_csv(folder / "audit.csv", index=False)
    logs, ic, weights = backtest(p, panel, signals, exits, extended=True)
    net = logs.pivot(index="end", columns="sleeve", values="net")
    report = pd.DataFrame({s: metrics(net[s], net.SPY) for s in net}).T
    report["excess_cagr"] = report.cagr - report.loc["SPY", "cagr"]
    if len(net) >= 12:
        tests = inference(net)
        tests.to_csv(folder / "significance.csv", index=False)
        print(tests.round(4).to_string(index=False))
    for name, frame in [
        ("returns", logs),
        ("holdings", weights),
        ("models", ic),
        ("metrics", report.reset_index(names="strategy")),
    ]:
        frame.to_csv(folder / f"{name}.csv", index=False)
    (folder / "risk.json").write_text(
        json.dumps({s: stress(net[s]) for s in net}, allow_nan=False)
    )
    print(
        "Research only. Verify historical coverage, exits and split basis before interpreting."
    )
    print(report.round(4).to_string())
    print(ic.groupby(["version", "model"])[["ic", "spread"]].mean().round(4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--months", type=int, default=60)
    args = parser.parse_args()
    run(args.folder, args.months)
