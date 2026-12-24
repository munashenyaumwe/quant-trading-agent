"""Analyze comparable SEC sections. Optional read-only research roles."""

import argparse
import json
import re
from pathlib import Path

import pandas as pd


def compare(rows, signal):
    cutoff = pd.Period(signal, freq="M").start_time.tz_localize("UTC")
    data = rows.assign(date=pd.to_datetime(rows.available, utc=True))
    data = data[data.date < cutoff].sort_values("date")
    keys = ["cik", "form", "fiscal_quarter", "section"]
    if data.duplicated(keys + ["accession"]).any() or data.isna().any().any():
        raise ValueError("Ambiguous evidence")
    result = []
    for _, group in data.groupby(keys):
        if len(group) < 2:
            continue
        a, b = list(group.tail(2).itertuples())
        if b.form not in ("10-Q", "10-K") or not 300 <= (b.date - a.date).days <= 430:
            continue

        def sentences(text):
            return {
                " ".join(x.lower().split())
                for x in re.split(r"(?<=[.!?])\s+", text)
                if x.strip()
            }

        before, after = sentences(a.text), sentences(b.text)
        if not before or not after:
            raise ValueError("Empty section")
        new = sorted(after - before)
        result.append(
            {
                "symbol": b.symbol,
                "section": b.section,
                "source": f"{a.accession}/{b.accession}",
                "available": b.available,
                "change": 1 - len(before & after) / len(before | after),
                "added": len(new),
                "removed": len(before - after),
                "excerpt": (
                    "Added: "
                    + " ".join(new)[:1600]
                    + " Removed: "
                    + " ".join(sorted(before - after))[:800]
                ),
            }
        )
    return pd.DataFrame(result)


def analyze(folder, signal, ai=False):
    changes = compare(pd.read_csv(folder / "sections.csv", dtype=str), signal)
    if changes.empty:
        raise ValueError("No comparable filings")
    dest = folder / "lab"
    dest.mkdir(exist_ok=True)
    changes.to_csv(dest / f"disclosures-{signal}.csv", index=False)
    if ai:
        from platform_cli import research

        top = changes.nlargest(5, "change").copy()
        top["excerpt"] = top.section + " " + top.excerpt
        notes = research(
            top,
            signal,
            roles=(
                "accounting quality",
                "legal and liquidity risk",
                "skeptical evidence reviewer",
            ),
        )
        (dest / f"review-{signal}.json").write_text(json.dumps(notes, indent=2))
    return changes


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("signal", type=lambda x: str(pd.Period(x, freq="M")))
    parser.add_argument("--ai", action="store_true")
    args = parser.parse_args()
    analyze(args.folder, args.signal, args.ai)
