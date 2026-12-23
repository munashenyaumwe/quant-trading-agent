"""Reconcile gaps without inventing delisting proceeds."""

import math
from collections import defaultdict

import pandas as pd


def retry(prices, gaps, fetch):
    prices = prices.copy()
    names = sorted(set(gaps.loc[gaps.reason == "incomplete_lookback", "symbol"]))
    changes = []
    for i in range(0, len(names), 8):
        batch = names[i : i + 8]
        data = fetch(batch, "2020-01-01", "2026-11-30", "1Month")
        for name in batch:
            rows = data.get(name, [])
            values = {
                pd.Period(b["t"][:7], freq="M"): float(b["c"])
                for b in rows
                if b["v"] > 0 and b["c"] > 0 and math.isfinite(b["c"])
            }
            if not values or name not in prices:
                continue
            known = prices[name].dropna()
            shared = known.index.intersection(list(values))
            if len(shared) < 2 or any(
                not math.isclose(known[m], values[m], abs_tol=0.011) for m in shared
            ):
                continue
            for m, c in values.items():
                if m in prices.index and pd.isna(prices.at[m, name]):
                    prices.at[m, name] = c
                    changes.append((str(m), name))
    return prices, pd.DataFrame(changes, columns=["month", "symbol"])


def verify(prices, gaps, fetch):
    requests = defaultdict(set)
    keys = set()
    for r in gaps.itertuples():
        if not r.reason.startswith("unresolved_"):
            continue
        end = pd.Period(r.month, freq="M")
        keys.add((end, r.symbol))
        for m in (end - 1, end):
            requests[m].add(r.symbol)
    marks = {}
    for m, names in sorted(requests.items()):
        data = fetch(
            ["SPY", *sorted(names)], str(m) + "-22", str(m.end_time.date()), "1Day"
        )
        dates = [
            b["t"][:10]
            for b in data.get("SPY", [])
            if b["v"] > 0 and b["t"][:7] == str(m)
        ]
        if not dates:
            continue
        date = max(dates)
        if int(date[-2:]) < m.days_in_month - 3:
            continue
        for name in ["SPY", *sorted(names)]:
            bars = [b for b in data.get(name, []) if b["t"][:10] == date and b["v"] > 0]
            if (
                len(bars) == 1
                and bars[0]["c"] > 0
                and math.isfinite(bars[0]["c"])
                and math.isclose(prices.at[m, name], bars[0]["c"], abs_tol=0.011)
            ):
                marks[m, name] = date
    overrides = {}
    audit = []
    for end, name in sorted(keys):
        entry = end - 1
        ok = all((m, s) in marks for m in (entry, end) for s in ("SPY", name))
        if ok:
            overrides[str(end), name] = (
                prices.at[end, name] / prices.at[entry, name] - 1
            )
        audit.append(
            (
                str(end),
                name,
                marks.get((entry, name)),
                marks.get((end, name)),
                "matched" if ok else "review",
            )
        )
    return overrides, pd.DataFrame(
        audit, columns=["month", "symbol", "entry_session", "end_session", "status"]
    )
