"""Research-only S&P candidate screen. Never writes to the execution universe."""

import io, json, os
from pathlib import Path
import pandas as pd
import requests
from market_data import download
from filings import refresh
from strategies import build
from execution import check

SOURCE = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"


def candidates(source):
    df = source[["Symbol", "CIK", "GICS Sector"]].copy()
    df.columns = ["symbol", "cik", "sector"]
    df.symbol = df.symbol.str.replace("-", ".", regex=False)
    if (
        not 490 <= len(df) <= 530
        or df.isna().any().any()
        or df.symbol.duplicated().any()
        or not df.symbol.str.fullmatch("[A-Z]{1,5}([.][A-Z])?").all()
    ):
        raise ValueError("Unexpected constituent list")
    df.cik = df.cik.astype(int)
    return df.sort_values("symbol")


def screen(root, month, source):
    root.mkdir(parents=True, exist_ok=True)
    universe = candidates(source)
    universe.to_csv(root / "universe.csv", index=False)
    excluded = {}
    names = sorted([*universe.symbol, "SPY"])
    prices = download(names, month, exclusions=excluded)
    raw = download(names, month, adjustment="raw", exclusions=excluded)
    facts = refresh(root, month, raw.iloc[-2], exclusions=excluded)
    eligible = universe[~universe.symbol.isin(excluded)].drop_duplicates("cik")
    duplicates = set(universe.symbol) - set(eligible.symbol) - set(excluded)
    excluded.update({symbol: "duplicate issuer" for symbol in duplicates})
    pd.Series(excluded, name="reason", dtype=str).rename_axis("symbol").to_csv(
        root / "exclusions.csv"
    )
    if len(eligible) < 250:
        raise ValueError("Insufficient coverage for broad screen")
    facts = facts[facts.symbol.isin(eligible.symbol)]
    prices = prices[sorted([*eligible.symbol, "SPY"])]
    plan, scores, report = build(prices, facts)
    check(plan)
    report.update(
        candidates=len(universe),
        eligible=len(eligible),
        excluded=len(excluded),
        source=SOURCE,
    )
    eligible.to_csv(root / "eligible.csv", index=False)
    facts.to_csv(root / "facts.csv", index=False)
    prices.to_csv(root / "prices.csv")
    scores.to_csv(root / "scores.csv")
    plan.to_csv(root / "research_plan.csv", index=False)
    (root / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    if "@" not in os.environ.get("SEC_USER_AGENT", ""):
        raise ValueError("Missing SEC contact")
    now = pd.Timestamp.now(tz="America/New_York")
    response = requests.get(SOURCE, timeout=30)
    response.raise_for_status()
    result = screen(
        Path("runtime/screens") / now.strftime("%Y%m%d-%H%M%S"),
        now.tz_localize(None).to_period("M") - 1,
        pd.read_csv(io.BytesIO(response.content)),
    )
    print(result)
