"""Replay cached source documents and compare material reported ratios."""

from pathlib import Path
import json, hashlib, gzip
import pandas as pd
import numpy as np
from filings import extract


def audit(root, month):
    u = pd.read_csv(root / "universe.csv").set_index("symbol")
    f = pd.read_csv(root / "facts.csv", float_precision="round_trip").set_index(
        "symbol"
    )
    if "factor_status" in u:
        u = u[u.factor_status == "eligible"]
        if u.empty:
            raise ValueError("No factor coverage")
    if not u.index.is_unique or not f.index.is_unique or set(u.index) != set(f.index):
        raise ValueError("Universe mismatch")
    for symbol, r in f.iterrows():
        path = root / "filings" / (str(r.sha256) + ".json")
        raw = (
            path.read_bytes()
            if path.exists()
            else gzip.decompress(path.with_suffix(".json.gz").read_bytes())
        )
        if hashlib.sha256(raw).hexdigest() != r.sha256:
            raise ValueError("Corrupt SEC archive")
        src = extract(
            json.loads(raw),
            symbol,
            u.loc[symbol, "sector"],
            u.loc[symbol, "cik"],
            month,
            r.raw_close,
        )
        for key in ["accessions", "available", "sector", "period", "cik"]:
            if src[key] != r[key]:
                raise ValueError("Source mismatch " + symbol)
        for key in ["roe", "leverage", "earnings_yield"]:
            if not np.isclose(src[key], r[key], rtol=1e-10, atol=1e-12):
                raise ValueError("Ratio mismatch " + symbol)
    return len(f)


if __name__ == "__main__":
    root = Path("runtime")
    print(
        audit(
            root,
            pd.Period(
                json.loads((root / "monitor.json").read_text())["month"], freq="M"
            ),
        )
    )
