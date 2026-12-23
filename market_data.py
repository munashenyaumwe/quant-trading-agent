"""Download adjusted monthly prices using paper account credentials only."""

from pathlib import Path
import requests
import pandas as pd
from execution import Alpaca
from agent import validate


def download(symbols, month, fetch=requests.get, adjustment="all", exclusions=None):
    header = Alpaca().headers
    index = pd.period_range(end=month, periods=120, freq="M")
    columns = {}
    for start in range(0, len(symbols), 40):
        batch = symbols[start : start + 40]
        query = dict(
            symbols=",".join(batch),
            timeframe="1Month",
            feed="sip",
            adjustment=adjustment,
            limit=10000,
            start=str(index[0].start_time.date()),
            end=str(index[-1].end_time.date()) + "T23:59:59Z",
        )
        rows = []
        while True:
            resp = fetch(
                "https://data.alpaca.markets/v2/stocks/bars",
                params=query,
                headers=header,
                timeout=30,
                allow_redirects=False,
            )
            resp.raise_for_status()
            payload = resp.json()
            for symbol, values in payload["bars"].items():
                rows.extend((symbol, b["t"][:7], b["c"]) for b in values)
            token = payload.get("next_page_token")
            if not token:
                break
            query["page_token"] = token
        for symbol in batch:
            series = pd.Series(
                {pd.Period(m, freq="M"): c for k, m, c in rows if k == symbol}
            ).reindex(index)
            if series.isna().any() or (series <= 0).any():
                if exclusions is not None and symbol != "SPY":
                    exclusions[symbol] = "incomplete " + adjustment + " prices"
                    continue
                raise ValueError("Missing month for " + symbol)
            columns[symbol] = series
    frame = pd.DataFrame(columns)
    validate(frame.pct_change(fill_method=None).iloc[1:])
    return frame


if __name__ == "__main__":
    root = Path("runtime")
    symbols = sorted(set(pd.read_csv(root / "facts.csv").symbol) | {"SPY"})
    month = pd.Timestamp.now(tz="America/New_York").tz_localize(None).to_period("M") - 1
    download(symbols, month).to_csv(root / "prices.csv", index_label="month")
