"""Independent research panels. Never write trading inputs."""

import argparse
import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from agent import URL, run
from evaluation import inference
from events import TERMINAL, settle
from historical import metrics
from simulation import step

MARKET = URL.rsplit("/", 1)[0] + "/F-F_Research_Data_Factors_CSV.zip"


def monthly(path, url, marker):
    if not path.exists():
        with urllib.request.urlopen(url, timeout=90) as response:
            body = response.read()
        with zipfile.ZipFile(io.BytesIO(body)) as z:
            if z.testzip():
                raise ValueError("Invalid data archive")
        path.write_bytes(body)
    with zipfile.ZipFile(path) as z:
        data = z.read(z.namelist()[0]).decode("latin1").replace("\r", "")
    table = (
        ((marker if marker.startswith(",") else "") + data.split(marker, 1)[1])
        .strip()
        .split("\n\n")[0]
    )
    frame = pd.read_csv(io.StringIO(table), index_col=0)
    frame.index = pd.to_datetime(frame.index.astype(str), format="%Y%m").to_period("M")
    frame.columns = frame.columns.str.strip()
    return frame.replace([-99.99, -999], np.nan) / 100


def summarize(net, ref, rf=0.0):
    stats = pd.DataFrame({s: metrics(net[s], net[ref], rf) for s in net}).T
    stats["excess_cagr"] = stats.cagr - stats.loc[ref, "cagr"]
    return stats.rename_axis("strategy").reset_index()


def decades(folder):
    industries = monthly(
        folder / "industry.zip", URL, "Average Value Weighted Returns -- Monthly"
    )
    market = monthly(folder / "market.zip", MARKET, ",Mkt-RF,SMB,HML,RF")
    rows = []
    for first in ("1980-01", "2006-01"):
        months = pd.period_range(first, periods=240, freq="M")
        training = pd.period_range(months[0] - 74, months[-1], freq="M")
        log, _ = run(industries.loc[training])
        net = log.pivot(index="month", columns="strategy", values="net")
        net.index = pd.PeriodIndex(net.index, freq="M")
        if not net.index.equals(months):
            raise ValueError("Calendar mismatch")
        rf = market.loc[months, "RF"]
        net["market"] = market.loc[months, "Mkt-RF"] + rf
        inference(net.sub(rf, axis=0).rename(columns={"market": "SPY"})).to_csv(
            folder / f"inference-{first}.csv", index=False
        )
        net.to_csv(folder / f"returns-{first}.csv")
        rows.append(
            summarize(net, "market", rf).assign(start=first, end=str(months[-1]))
        )
    return pd.concat(rows, ignore_index=True)


def index_replay(prices, members, months, exits, no_entry=frozenset()):
    if not prices.columns.is_unique or not prices.index.is_unique:
        raise ValueError("Duplicate prices")
    if not months.equals(pd.period_range(months[0], periods=len(months), freq="M")):
        raise ValueError("Calendar gap")
    rows = []
    missing = []
    allocations = []
    prior = {}
    for end in months:
        entry = end - 1
        cutoff = str(entry.start_time.date())
        active = members[
            (members.start_date < cutoff)
            & ((members.end_date == "") | (members.end_date >= cutoff))
        ]
        if active.ticker.duplicated().any() or active.empty:
            raise ValueError("Bad membership")
        names = sorted(active.ticker)
        removals = set(
            active.loc[active.end_date.str[:7].isin([str(entry), str(end)]), "ticker"]
        )
        hist = prices.reindex(
            index=pd.period_range(end=entry - 1, periods=13, freq="M"), columns=names
        )
        valid = ((hist > 0) & np.isfinite(hist)).all()
        for s in valid.index[~valid]:
            missing.append((str(end), s, "incomplete_lookback"))
        hist = hist.loc[:, valid]
        if hist.shape[1] < 20:
            raise ValueError("Too few complete histories")
        r = hist.pct_change(fill_method=None).iloc[1:]
        for label, score in [
            ("momentum", hist.iloc[-1] / hist.iloc[-12]),
            ("low_vol", -r.std()),
            ("reversal", -r.iloc[-1]),
        ]:
            selected = score.nlargest(20).index
            w = pd.Series(0.05, index=selected)
            pair = prices.reindex(index=[entry, end], columns=selected)
            ratio = pair.iloc[1] / pair.iloc[0]
            for s in selected:
                if (str(end), s) in exits:
                    ratio.at[s] = 1 + exits[str(end), s]
                elif s in removals or not (
                    np.isfinite(pair[s]).all() and (pair[s] > 0).all()
                ):
                    ratio.at[s] = np.nan
                    missing.append((str(end), s, "unresolved_" + label))
                allocations.append((str(end), label, s))
            # Never redistribute a failed order to the remaining winners.
            cash_names = [s for s in selected if (str(end), s) in no_entry]
            old = prior.get(label, pd.Series(dtype=float))
            if not np.isfinite(ratio).all():
                net = np.nan
                prior[label] = None
            else:
                if cash_names:
                    # Both current and prior positions exclude cash from turnover.
                    previous = old if old is not None else pd.Series(dtype=float)
                    traded = w.drop(cash_names).sub(previous, fill_value=0).abs().sum()
                    gross = (w * ratio).sum()
                    net = gross * (1 - 0.001 * traded) - 1
                    prior[label] = (w * ratio / gross).drop(cash_names)
                else:
                    net, prior[label] = step(
                        w, ratio, old if old is not None else pd.Series(dtype=float)
                    )
                prior[label] = prior[label].drop(
                    [
                        s
                        for s in selected
                        if (str(end), s) in TERMINAL and (str(end), s) in exits
                    ],
                    errors="ignore",
                )
                if old is None:
                    net = np.nan
            rows.append((str(end), label, net, len(active), len(hist.columns)))
        spy = prices.loc[[entry, end], "SPY"]
        if not np.isfinite(spy).all() or (spy <= 0).any():
            raise ValueError("Missing SPY")
        rows.append(
            (
                str(end),
                "SPY",
                spy.iloc[1] / spy.iloc[0] * (0.999 if end == months[0] else 1) - 1,
                len(active),
                len(hist.columns),
            )
        )
    return (
        pd.DataFrame(rows, columns=["month", "strategy", "net", "members", "covered"]),
        pd.DataFrame(missing, columns=["month", "symbol", "reason"]),
        pd.DataFrame(allocations, columns=["month", "strategy", "symbol"]),
    )


def broad(folder, fetch=None):
    members = pd.read_csv("research/intervals.csv", keep_default_na=False)
    path = folder / "index_prices.csv"
    if not path.exists():
        from discovery import bars
        from execution import Alpaca

        data = bars(
            folder / "cache",
            Alpaca(),
            sorted(set(members.ticker) | {"SPY"}),
            "2020-01-01",
            "2026-11-30",
            "1Month",
            "all",
        )
        pd.DataFrame(
            {k: {v["t"][:7]: v["c"] for v in b} for k, b in data.items()}
        ).to_csv(path)
    prices = pd.read_csv(path, index_col=0)
    prices.index = pd.PeriodIndex(prices.index, freq="M")
    exits = {}
    if (folder / "index_exits.csv").exists():
        for row in pd.read_csv(folder / "index_exits.csv").itertuples():
            key = (row.month, row.symbol)
            if (
                key in exits
                or not np.isfinite(row.total_return)
                or row.total_return < -1
                or not isinstance(row.source, str)
                or not row.source.strip()
            ):
                raise ValueError("Invalid exit")
            exits[key] = row.total_return
    no_entry = set()
    months = pd.period_range("2021-03", "2026-11", freq="M")
    results, gaps, picks = index_replay(prices, members, months, exits, no_entry)
    if fetch is not None:
        from repair import retry, verify

        prices, changes = retry(prices, gaps, fetch)
        changes.to_csv(folder / "index_backfills.csv", index=False)
        if len(changes):
            results, gaps, picks = index_replay(
                prices, members, months, exits, no_entry
            )
        checked, audit = verify(prices, gaps, fetch)
        # Suppress failed entries only on the reconciled replay.
        checked.update(settle(audit, folder))
        checked.update(
            {
                (r.month, r.symbol): 0.0
                for r in audit.itertuples()
                if r.status == "no_entry"
            }
        )
        audit.to_csv(folder / "index_audit.csv", index=False)
        prices.to_csv(folder / "index_reconciled.csv")
        print(
            "Backfilled closes",
            len(changes),
            "Matched pairs",
            sum(audit.status == "matched"),
            "Review",
            len(audit) - len(checked),
        )
        exits.update(checked)
        no_entry = {
            (r.month, r.symbol) for r in audit.itertuples() if r.status == "no_entry"
        }
        results, gaps, picks = index_replay(prices, members, months, exits, no_entry)
    for name, df in [
        ("index_returns", results),
        ("coverage_gaps", gaps),
        ("index_picks", picks),
    ]:
        df.to_csv(folder / f"{name}.csv", index=False)
    net = results.pivot(index="month", columns="strategy", values="net")
    print(
        "Incomplete net months including turnover",
        net.isna().sum().to_dict(),
        "Incomplete lookbacks",
        sum(gaps.reason == "incomplete_lookback"),
    )
    reports = [summarize(net.dropna(axis=1), "SPY").assign(scenario="complete")]
    unresolved = gaps[gaps.reason.str.startswith("unresolved_")]
    if len(unresolved):
        for assumption in [-1.0, 0.0]:
            overrides = {
                (r.month, r.symbol): assumption for r in unresolved.itertuples()
            }
            alternative, _, _ = index_replay(
                prices, members, months, exits | overrides, no_entry
            )
            panel = alternative.pivot(index="month", columns="strategy", values="net")
            if panel.isna().any().any():
                raise ValueError("Incomplete scenario")
            reports.append(
                summarize(panel, "SPY").assign(scenario=f"assumed_{assumption:.0%}")
            )
    return pd.concat(reports, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", action="store_true")
    parser.add_argument("--repair", action="store_true")
    args = parser.parse_args()
    if args.repair:
        from discovery import bars
        from execution import Alpaca

        api = Alpaca()
        args.index = True

        def fetch(names, start, end, frame):
            return bars(folder / "repair_cache", api, names, start, end, frame, "all")

    folder = Path("runtime/validation")
    folder.mkdir(exist_ok=True, parents=True)
    for name, fn in [("decades", decades), ("index", broad)]:
        if name == "index" and not args.index:
            continue
        report = broad(folder, fetch) if name == "index" and args.repair else fn(folder)
        report.to_csv(folder / f"{name}_metrics.csv", index=False)
        print(report.round(4).to_string(index=False))
    inputs = [
        *folder.glob("*.zip"),
        *folder.glob("index_*.csv"),
        Path("research/intervals.csv"),
        Path("validation.py"),
        Path("agent.py"),
        Path("repair.py"),
        Path("events.py"),
    ]
    (folder / "manifest.json").write_text(
        json.dumps({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs})
    )
