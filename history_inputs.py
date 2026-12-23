"""Fetch read-only inputs for an isolated research run."""

import os
import shutil
from pathlib import Path

import pandas as pd

from discovery import bars, get
from execution import Alpaca


def download(folder, members, first, last):
    contact = os.environ["SEC_USER_AGENT"]
    if "@" not in contact:
        raise ValueError("Configure SEC_USER_AGENT")
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(members, folder / "members.csv")
    u = pd.read_csv(members, keep_default_na=False)
    sec = folder / "sec"
    sec.mkdir(exist_ok=True)
    api = Alpaca()
    for mode, file in [("all", "adjusted"), ("raw", "raw")]:
        series = bars(
            folder / "cache",
            api,
            sorted(set(u.symbol) | {"SPY"}),
            first.start_time.date(),
            last.end_time.date(),
            "1Month",
            mode,
        )
        p = pd.DataFrame(
            {k: {b["t"][:7]: b["c"] for b in v} for k, v in series.items()}
        )
        p = p.reindex(pd.period_range(first, last, freq="M").astype(str))
        if p.SPY.isna().any():
            raise ValueError("Incomplete benchmark")
        p.to_csv(folder / f"{file}.csv")
    for cik in u.cik.unique():
        path = sec / f"{int(cik)}.json"
        if path.exists():
            continue
        payload = get(
            f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json",
            {"User-Agent": contact},
        )
        if payload is not None:
            import json

            path.write_text(json.dumps(payload))
        else:
            print("Missing SEC", cik)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--expanded", action="store_true")
    args = parser.parse_args()
    folder = Path(
        "runtime/historical_expanded" if args.expanded else "runtime/historical_sample"
    )
    download(
        folder,
        Path("research/expanded.csv" if args.expanded else "research/sample.csv"),
        pd.Period("2016-01"),
        pd.Period("2026-11"),
    )
    # ATVI cash consideration. Treat delayed entries after closing as cash.
    p = pd.read_csv(folder / "adjusted.csv", index_col=0)
    raw = pd.read_csv(folder / "raw.csv", index_col=0)
    if not raw.at["2023-09", "ATVI"] > 0:
        raise ValueError("Check ATVI prices")
    p.loc["2023-10":"2023-12", "ATVI"] = (
        p.at["2023-09", "ATVI"] * 95 / raw.at["2023-09", "ATVI"]
    )
    p.to_csv(folder / "adjusted.csv")
    pd.DataFrame(
        [
            ["2023-10", "ATVI", 95 / raw.at["2023-09", "ATVI"] - 1],
            ["2023-11", "ATVI", 0],
            ["2023-12", "ATVI", 0],
        ],
        columns=["end", "symbol", "total_return"],
    ).to_csv(folder / "exits.csv", index=False)

    if args.expanded:
        from history_screen import generate

        generate(folder, Alpaca(), pd.period_range("2023-04", "2026-09", freq="M"))
