"""Research-only corporate actions. Raw SIP closes on the dates below."""

from pathlib import Path

import pandas as pd

SOURCES = [
    "https://www.sec.gov/Archives/edgar/data/701985/000114036121026658/nt10026698x7_ex99-1.htm",
    "https://ir.amd.com/contacts-faq/faq",
    "https://www.sec.gov/Archives/edgar/data/1492633/000119312522260583/d407513dex991.htm",
    "https://www.fdic.gov/system/files/2024-07/first-republic-faq.pdf#page=1",
    "https://www.sec.gov/Archives/edgar/data/2005951/000200595124000010/R10.htm",
    "https://www.capitalone.com/about/newsroom/capital-one-completes-acquisition-of-discover/?v=1791031680407",
    "https://www.sec.gov/Archives/edgar/data/883241/000088324125000024/R12.htm",
    "https://www.sec.gov/Archives/edgar/data/1645590/000164559026000080/hpe-20260731.htm",
    "https://www.sec.gov/Archives/edgar/data/55067/000119312525315130/d90636dex991.htm",
    "https://www.sec.gov/Archives/edgar/data/859737/000119312526144632/d135035d8k.htm",
    "https://infomemo.theocc.com/infomemos?number=52358#page=1",
    "https://newsroom.kellanova.com/2025-10-24-Kellanova-Declares-Regular-Dividend-of-0-58-per-Share-for-Fourth-Quarter",
    "https://investors.bbwinc.com/stock-performance/dividends-stock-splits/",
]
# end, ticker, raw entry, cash including dividends, successor stock value, evidence
EVENTS = [
    ("2021-08", "LB", 80.07, 0.15, 67.48 + 66.30 / 3, [0, 12]),
    ("2021-09", "LB", None, 0, 0, [0]),
    ("2022-02", "XLNX", 193.55, 0, 1.7234 * 123.34, [1]),
    ("2022-11", "NLSN", None, 0, 0, [2]),
    ("2023-05", "FRC", 3.51, None, None, [3, 10]),
    ("2023-06", "FRC", None, 0, 0, [3, 10]),
    ("2024-07", "WRK", 50.26, 5, 44.84, [4]),
    ("2025-06", "DFS", None, 0, 0, [5]),
    ("2025-07", "ANSS", 351.22, 197, 0.345 * 633.47, [6]),
    ("2025-07", "JNPR", 39.93, 40, 0, [7]),
    ("2025-12", "K", 83.64, 83.50 + 0.58, 0, [8, 11]),
    ("2026-01", "K", None, 0, 0, [8]),
    ("2026-05", "HOLX", None, 0, 0, [9]),
]
TERMINAL = {
    (m, s) for m, s, p, cash, *_ in EVENTS if p is not None and cash is not None
}


def settle(audit, folder: Path):
    overrides = {}
    ledger = []
    for m, s, p, cash, stock, refs in EVENTS:
        mask = (audit.month == m) & (audit.symbol == s) & (audit.status == "review")
        if not mask.any():
            continue
        status = "review"
        if p is None:
            status = "no_entry"
        elif cash is not None:
            status = "modeled_event"
            overrides[m, s] = (cash + stock * 0.999) / p - 1
        audit.loc[mask, "status"] = status
        ledger.append(
            [m, s, status, p, cash, stock, " ".join(SOURCES[i] for i in refs)]
        )
    pd.DataFrame(
        ledger,
        columns=[
            "month",
            "symbol",
            "status",
            "raw_entry",
            "cash",
            "successor_value",
            "sources",
        ],
    ).to_csv(folder / "index_events.csv", index=False)
    return overrides
