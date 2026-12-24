"""Paired earnings-yield shadow portfolio from the locked FCF universe."""

import json

import numpy as np
import pandas as pd

from prospective import save
from strategies import select


def shadow(root, prices, now):
    month = now.to_period("M")
    if month < pd.Period("2027-01"):
        return
    if prices.index[-1] != month - 1:
        raise ValueError("Stale shadow prices")
    base = root / "fcf_study"
    dest = root / "alpha_shadow"
    dest.mkdir(exist_ok=True)
    source = base / f"cohort-{month}.json"
    target = dest / source.name
    if source.exists() and not target.exists() and now.day <= 24:
        snap = json.loads(source.read_text())
        if snap["entry"] != str(month) or pd.Timestamp(snap["created"]) > now:
            raise ValueError("Invalid shadow date")
        f = pd.DataFrame.from_dict(snap["inputs"], orient="index").sort_index()
        save(
            target,
            {
                "created": now.isoformat(),
                "entry": str(month),
                "names": select(f.earnings_yield, f.sector),
                "benchmark": "SPY",
            },
        )
    rows = []
    for file in sorted(dest.glob("cohort-*.json")):
        data = json.loads(file.read_text())
        t = pd.Period(data["entry"])
        if t + 1 >= month:
            continue
        result = dest / f"result-{t}.json"
        if not result.exists():
            pair = prices.reindex(index=[t, t + 1], columns=data["names"] + ["SPY"])
            bad = pair.columns[~(np.isfinite(pair) & (pair > 0)).all()].tolist()
            if bad:
                rows.append([str(t), None, None, " ".join(bad)])
                continue
            ret = pair.iloc[1] / pair.iloc[0] * 0.999**2 - 1
            save(result, {"value": float(ret.iloc[:-1].mean()), "SPY": float(ret.SPY)})
        record = json.loads(result.read_text())
        rows.append([str(t), record["value"], record["SPY"], ""])
    pd.DataFrame(rows, columns=["entry", "value", "SPY", "missing"]).to_csv(
        dest / "paired.csv", index=False
    )
