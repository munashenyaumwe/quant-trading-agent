"""Time-ordered feature diagnostics. All outputs isolated from the broker."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from agent import features
from historical import outcome
from strategies import forecast


def annual(payload, cutoff):
    data = payload["facts"]["us-gaap"]

    def series(tag, unit="USD"):
        rows = data.get(tag, {}).get("units", {}).get(unit, [])
        valid = [
            r
            for r in rows
            if r["form"] in ("10-K", "10-K/A")
            and r["filed"] < cutoff
            and r["end"] <= r["filed"]
            and (
                "start" not in r
                if tag == "Assets"
                else "start" in r
                and 330
                <= (pd.Timestamp(r["end"]) - pd.Timestamp(r["start"])).days
                <= 380
            )
        ]
        return {
            r["end"]: float(r["val"]) for r in sorted(valid, key=lambda r: r["filed"])
        }

    assets = series("Assets")
    income = series("NetIncomeLoss")
    cfo = series("NetCashProvidedByUsedInOperatingActivities")
    capex = series("PaymentsToAcquirePropertyPlantAndEquipment")
    dates = sorted(assets.keys() & income.keys())
    if len(dates) < 2:
        return {}
    a, b = dates[-2:]
    if (
        not 330 <= (pd.Timestamp(b) - pd.Timestamp(a)).days <= 380
        or (pd.Timestamp(cutoff) - pd.Timestamp(b)).days > 550
        or min(assets[a], assets[b]) <= 0
    ):
        return {}
    out = {"roa_change": income[b] / assets[b] - income[a] / assets[a]}
    if b in cfo:
        out["cash_conversion"] = (cfo[b] - income[b]) / assets[b]
        if b in capex:
            out["fcf_assets"] = (cfo[b] - abs(capex[b])) / assets[b]
    return out


def revisions(frame, cutoff):
    # Compare two archived estimates for the same future fiscal period.
    past = frame[(frame["asof"] < cutoff) & (frame.period >= cutoff)].sort_values(
        "asof"
    )
    result = {}
    for (s, _), g in past.groupby(["symbol", "period"]):
        old = g[g["asof"] <= cutoff - pd.Timedelta(days=30)]
        if s in result or old.empty:
            continue
        a, b = old.iloc[-1], g.iloc[-1]
        if (
            (cutoff - a["asof"]).days <= 45
            and (cutoff - b["asof"]).days <= 7
            and abs(a.eps) > 0.01
        ):
            result[s] = (b.eps - a.eps) / abs(a.eps)
    return pd.Series(result, dtype=float)


def run(folder):
    p = pd.read_csv(folder / "adjusted.csv", index_col=0)
    p.index = pd.PeriodIndex(p.index, freq="M")
    panel = pd.read_csv(folder / "audit.csv")
    panel = panel[panel.status != "ineligible"]
    exits = {
        (r.end, r.symbol): r.total_return
        for r in pd.read_csv(folder / "exits.csv").itertuples()
    }
    path = folder / "estimates.csv"
    estimates = None
    if path.exists():
        estimates = pd.read_csv(path)
        for col in ["asof", "period"]:
            estimates[col] = pd.to_datetime(estimates[col], utc=True)
        if (
            estimates.duplicated(["asof", "symbol", "period"]).any()
            or not np.isfinite(estimates.eps).all()
        ):
            raise ValueError("Invalid consensus")
    else:
        print("No vintage estimates.csv. Analyst revisions skipped.")
    facts = []
    for cik, g in panel.groupby("cik"):
        path = folder / "sec" / f"{int(cik)}.json"
        if not path.exists():
            continue
        payload = json.loads(path.read_bytes())
        if int(payload["cik"]) != cik:
            raise ValueError("CIK mismatch")
        for r in g.itertuples():
            cutoff = pd.Period(r.signal).start_time - pd.Timedelta(days=1)
            facts.append(
                {
                    "symbol": r.symbol,
                    "signal": r.signal,
                    **annual(payload, str(cutoff.date())),
                }
            )
    facts = pd.DataFrame(facts)
    rows = []
    for signal, g in panel.groupby("signal"):
        t = pd.Period(signal)
        hist = p.loc[:t, sorted(g.symbol)].tail(88).dropna(axis=1)
        r = hist.pct_change(fill_method=None).iloc[1:]
        x = features(r)
        y = outcome(p, t, r.columns, exits).rank()

        def measure(matrix, key, signal=signal, y=y):
            for k, s in matrix.items():
                v = s.dropna()
                if len(v) >= 20 and v.nunique() > 1:
                    rows.append(
                        [signal, key, k, len(v), v.rank().corr(y.loc[v.index].rank())]
                    )

        base = forecast(x, r.values, len(r) - 1)
        base.index = r.columns
        measure(base, "full")
        for i, name in enumerate(
            ["trend3", "trend6", "trend11", "vol12", "last_return"]
        ):
            subset = forecast(np.delete(x, i, axis=2), r.values, len(r) - 1)
            subset.index = r.columns
            measure(subset, "without_" + name)
        extra = (
            facts[facts.signal == signal]
            .set_index("symbol")
            .drop(columns="signal")
            .reindex(r.columns)
        )
        if estimates is not None:
            extra["revision30"] = revisions(estimates, t.start_time.tz_localize("UTC"))
        measure(extra, "candidate")
    result = pd.DataFrame(rows, columns=["signal", "experiment", "model", "n", "ic"])
    wide = result[result.experiment == "full"].set_index(["signal", "model"]).ic
    result["delta"] = result.ic - result.set_index(["signal", "model"]).index.map(
        wide
    ).to_numpy(dtype=float)
    dest = folder / "lab"
    dest.mkdir(exist_ok=True)
    result.to_csv(dest / "attribution.csv", index=False)
    summary = result.groupby(["experiment", "model"]).agg(
        months=("ic", "count"), ic=("ic", "mean"), delta=("delta", "mean")
    )
    summary.to_csv(dest / "attribution_summary.csv")
    print(summary.round(4))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
