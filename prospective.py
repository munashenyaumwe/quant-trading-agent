"""Independent monthly research cohorts. No trade or routing interface."""

import gzip
import hashlib
import json

import numpy as np
import pandas as pd

from signals import annual
from strategies import select


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False, sort_keys=True)


def study(root, prices, facts, now):
    entry = now.to_period("M")
    if entry < pd.Period("2027-01"):
        return "pending January 2027"
    if prices.index[-1] != entry - 1:
        raise ValueError("Stale signal")
    dest = root / "fcf_study"
    dest.mkdir(exist_ok=True)
    complete = []
    missing = []
    for file in sorted(dest.glob("cohort-*.json")):
        cohort = json.loads(file.read_text())
        t = pd.Period(cohort["entry"])
        if t + 1 >= entry:
            continue
        mark = dest / f"result-{t}.json"
        if not mark.exists():
            groups = cohort["groups"]
            names = sorted(set().union(*groups.values()))
            pair = prices.reindex(index=[t, t + 1], columns=names)
            bad = pair.columns[~(np.isfinite(pair) & (pair > 0)).all()].tolist()
            if bad:
                missing.append([str(t), bad])
                continue
            ratio = pair.iloc[1] / pair.iloc[0]
            save(
                mark,
                {
                    k: float(ratio.loc[v].mean() * 0.999**2 - 1)
                    for k, v in groups.items()
                },
            )
        complete.append(t)
    streak = 0
    while entry - 2 - streak in complete:
        streak += 1
    status = {
        "consecutive": streak,
        "missing": missing,
        "review": streak >= 12,
        "promotion": False,
    }
    path = dest / f"cohort-{entry}.json"
    if path.exists() or now.day > 24:
        return status
    values = {}
    for r in facts.itertuples():
        raw = gzip.decompress((root / "filings" / (r.sha256 + ".json.gz")).read_bytes())
        payload = json.loads(raw)
        if hashlib.sha256(raw).hexdigest() != r.sha256 or int(payload["cik"]) != r.cik:
            raise ValueError("Unverified filing")
        values[r.symbol] = annual(
            payload, str(((entry - 1).start_time - pd.Timedelta(days=1)).date())
        ).get("fcf_assets")
    f = facts.set_index("symbol").sort_index()
    f["fcf"] = pd.Series(values, dtype=float)
    f = f.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["fcf", "roe", "earnings_yield", "sector"]
    )
    groups = {
        "fcf": select(f.fcf, f.sector),
        "control": select(f.roe.rank() + f.earnings_yield.rank(), f.sector),
        "SPY": ["SPY"],
    }
    save(
        path,
        {
            "entry": str(entry),
            "signal": str(entry - 1),
            "end": str(entry + 1),
            "created": now.isoformat(),
            "groups": groups,
            "inputs": f[["sha256", "fcf", "sector", "roe", "earnings_yield"]].to_dict(
                "index"
            ),
        },
    )
    return status
