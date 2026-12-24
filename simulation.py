"""Prospective monthly replay. No model fitting or selection on realized outcomes."""

import json

import numpy as np
import pandas as pd

from execution import check

MONTHS = 60
COST = 0.001


def stress(series):
    values = np.asarray(series, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all() or (values < -1).any():
        raise ValueError("Invalid monthly returns")
    if len(values) < MONTHS:
        return {"status": "insufficient_history", "months": len(values)}
    values = values[-MONTHS:]
    # Same seed and calendar across sleeves. Preserve adjacent quarter-length runs.
    starts = np.random.default_rng(42).integers(0, MONTHS, (10000, 20, 1))
    paths = values[(starts + np.arange(3)) % MONTHS].reshape(10000, 60)
    wealth = np.cumprod(1 + paths, axis=1)
    dd = (wealth / np.maximum(1, np.maximum.accumulate(wealth, axis=1)) - 1).min(axis=1)
    return {
        "status": "estimated",
        "months": MONTHS,
        "loss_probability": float((wealth[:, -1] < 1).mean()),
        "drawdown_p05": float(np.quantile(dd, 0.05)),
        "terminal_p05": float(np.quantile(wealth[:, -1], 0.05)),
    }


def step(weights, relatives, prior):
    if (
        not weights.index.equals(relatives.index)
        or not np.isfinite(relatives).all()
        or (relatives < 0).any()
    ):
        raise ValueError("Invalid holding returns")
    traded = weights.sub(prior, fill_value=0).abs().sum()
    end = weights * relatives
    gross = end.sum()
    return float(gross * (1 - COST * traded) - 1), end / gross if gross else pd.Series(
        dtype=float
    )


def freeze(root, plan, month, now):
    check(plan)
    entry = now.to_period("M")
    # Never assume a late-month preparation preceded the last trading close.
    if month != entry - 1 or now.day > 24:
        return
    folder = root / "forward"
    folder.mkdir(exist_ok=True)
    path = folder / f"{entry}.csv"
    if not path.exists():
        plan.assign(created=now.isoformat(), signal=str(month), target_offset=2).to_csv(
            path, index=False, mode="x"
        )


def replay(root, prices, report, write=False):
    folder = root / "forward"
    last = prices.index[-1]
    names = set(report["risk"]) - {"SPY"}
    samples = {s: [] for s in names}
    prior = {}
    logs = []
    for entry in pd.period_range(end=last - 1, periods=MONTHS + 1, freq="M"):
        path = folder / f"{entry}.csv"
        if not path.exists():
            prior.clear()
            for s in names:
                samples[s].clear()
            continue
        plan = pd.read_csv(path, keep_default_na=False)
        check(plan)
        created = pd.Timestamp(plan.created.iloc[0])
        if (
            plan.created.nunique() != 1
            or created.to_period("M") != entry
            or created.day > 24
            or not (plan.signal == str(entry - 1)).all()
        ):
            raise ValueError("Invalid forward cohort")
        for s in sorted(names):
            if s in {"ml", "ensemble"} and (
                "target_offset" not in plan or not plan.target_offset.eq(2).all()
            ):
                prior.pop(s, None)
                samples[s].clear()
                continue
            w = plan[plan.sleeve == s].set_index("symbol").cents / 2000000
            mark = folder / f"{entry}-{s}.json"
            if mark.exists():
                ratios = pd.Series(json.loads(mark.read_text()), dtype=float)
            else:
                pair = prices.reindex(index=[entry, entry + 1], columns=w.index)
                if (
                    not write
                    or not np.isfinite(pair).all().all()
                    or (pair <= 0).any().any()
                ):
                    samples[s].clear()
                    prior.pop(s, None)
                    logs.append(
                        {"entry": str(entry), "sleeve": s, "status": "missing_prices"}
                    )
                    continue
                ratios = pair.iloc[1] / pair.iloc[0]
                if write:
                    with mark.open("x") as out:
                        json.dump(ratios.to_dict(), out, allow_nan=False)
            net, prior[s] = step(w, ratios, prior.get(s, pd.Series(dtype=float)))
            samples[s].append(net)
            logs.append(
                {"entry": str(entry), "sleeve": s, "status": "marked", "net": net}
            )
    for s in names:
        report["risk"][s] = stress(samples[s])
    if write:
        pd.DataFrame(logs, columns=["entry", "sleeve", "status", "net"]).to_csv(
            root / "forward_returns.csv", index=False
        )
