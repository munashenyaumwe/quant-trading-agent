"""Policy for supervised paper trading and monthly research cohorts."""

import math
import pandas as pd
from execution import check

RESEARCH = {"ml": "shadow", "ensemble": "quarantine"}
KNOWN = {name + " negative recent IC" for name in ("ridge", "lightgbm", "xgboost")}


def route(plan, report):
    check(plan)
    if set(report["alerts"]) - KNOWN:
        raise ValueError("Unclassified global alert")
    if set(report["risk"]) != set(plan.sleeve):
        raise ValueError("Incomplete risk report")
    modes = {}
    for sleeve, risk in report["risk"].items():
        if risk.get("status") == "insufficient_history":
            modes[sleeve] = RESEARCH.get(sleeve, "risk_cash")
            continue
        dd = risk["drawdown_p05"]
        if not math.isfinite(dd) or not -1 <= dd <= 0:
            raise ValueError("Invalid drawdown")
        modes[sleeve] = RESEARCH.get(sleeve, "paper" if dd >= -0.6 else "risk_cash")
    return modes


def targets(plan, modes):
    return (
        plan[plan.sleeve.map(modes) == "paper"].groupby("symbol").cents.sum().to_dict()
    )


def record(root, plan, prices, report, now):
    modes = route(plan, report)
    routed = plan.assign(mode=plan.sleeve.map(modes))
    routed.to_csv(root / "routes.csv", index=False)
    history = root / "shadow"
    history.mkdir(exist_ok=True)
    # Lock weights before a future month-end close. Never backdate returns.
    entry = now.to_period("M")
    path = history / f"{entry}.csv"
    if not path.exists():
        cohort = routed[routed["mode"].isin(RESEARCH.values())]
        cohort.to_csv(path, index=False, mode="x")
    rows = []
    for path in sorted(history.glob("????-??.csv")):
        start = pd.Period(path.stem, freq="M")
        if start >= prices.index[-1]:
            continue
        for name, g in pd.read_csv(path).groupby("sleeve"):
            row = dict(entry=str(start), end=str(start + 1), sleeve=name)
            if start not in prices.index or set(g.symbol) - set(prices.columns):
                row.update(status="missing_prices")
            else:
                change = (
                    prices.loc[start + 1, g.symbol].values
                    / prices.loc[start, g.symbol].values
                    - 1
                )
                pnl = float(change @ g.cents.values / 100)
                row.update(
                    status="marked",
                    pnl_usd=pnl,
                    return_pct=pnl / 200,
                    spy_pct=100
                    * (prices.loc[start + 1, "SPY"] / prices.loc[start, "SPY"] - 1),
                )
            rows.append(row)
    pd.DataFrame(
        rows,
        columns=[
            "entry",
            "end",
            "sleeve",
            "status",
            "pnl_usd",
            "return_pct",
            "spy_pct",
        ],
    ).to_csv(root / "shadow_returns.csv", index=False)
    report["routes"] = modes
    report["cash_reserve_usd"] = 100000 - sum(targets(plan, modes).values()) / 100
