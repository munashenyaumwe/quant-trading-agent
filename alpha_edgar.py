"""Expand prior-year disclosure comparisons over the historical study."""

import json
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests

from disclosures import compare
from narratives import get, sections


def fetch(url):
    for wait in [5, 30, None]:
        try:
            return get(url)
        except (requests.RequestException, RuntimeError) as err:
            if str(err) == "SEC HTTP 404":
                raise ValueError("Missing SEC filing") from err
            if wait is None or str(err) == "SEC HTTP 403":
                raise
            time.sleep(wait)


def cached(path, load):
    if path.exists():
        return json.loads(path.read_text())
    data = load()
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)
    return data


def extract_pair(cik, symbol, a, b, cache):
    records = []
    for r in (a, b):
        acc = r.accessionNumber
        if not re.fullmatch(r"\d{10}-\d{2}-\d{6}", acc) or not re.fullmatch(
            r"[\w.-]+\.html?", r.primaryDocument, re.IGNORECASE
        ):
            raise ValueError("Unexpected SEC reference")
        url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{r.primaryDocument}"

        def read(url=url, form=r.form):
            return dict(sections(fetch(url), form))

        for section, body in cached(cache / (acc + ".json"), read).items():
            records.append(
                {
                    "cik": cik,
                    "symbol": symbol,
                    "form": r.form,
                    "fiscal_quarter": "same",
                    "section": section,
                    "accession": acc,
                    "available": r.public.isoformat(),
                    "text": body,
                }
            )
    if not records:
        return []
    return compare(
        pd.DataFrame(records), str(b.public.tz_localize(None).to_period("M") + 1)
    ).to_dict("records")


def pairs(recent, start, end):
    f = pd.DataFrame(recent)
    f = f[f.form.isin(["10-Q", "10-K"])].copy()
    f["public"] = pd.to_datetime(f.acceptanceDateTime, utc=True, format="mixed")
    f["period"] = pd.to_datetime(f.reportDate)
    f = f[f.public < end].sort_values("public")
    for _, g in f.groupby("form"):
        for b in g[g.public >= start].itertuples():
            prior = g[
                (b.period - g.period).dt.days.between(330, 380) & (g.public < b.public)
            ]
            if len(prior) == 1:
                yield prior.iloc[0], b


def run(folder):
    cache = folder / "lab/edgar"
    cache.mkdir(parents=True, exist_ok=True)
    audit = pd.read_csv(folder / "audit.csv")
    start = pd.Timestamp(audit.signal.min(), tz="UTC") - pd.Timedelta(days=180)
    end = pd.Timestamp(audit.signal.max(), tz="UTC")
    rows = []
    coverage = []
    for n, r in enumerate(
        audit[audit.status == "ok"].drop_duplicates(["cik", "symbol"]).itertuples(), 1
    ):
        cik = int(r.cik)
        url = f"https://data.sec.gov/submissions/CIK{cik:010}.json"
        profile = cached(
            cache / f"{cik}-{end.date()}.json", lambda url=url: json.loads(fetch(url))
        )
        if int(profile["cik"]) != cik:
            raise ValueError("Issuer mismatch")
        before = len(rows)
        errors = 0
        attempts = 0
        for a, b in pairs(profile["filings"]["recent"], start, end):
            attempts += 1
            try:
                rows.extend(extract_pair(cik, r.symbol, a, b, cache))
            except ValueError as error:
                errors += 1
                print(r.symbol, b.accessionNumber, str(error))
        coverage.append([r.symbol, attempts, len(rows) - before, errors])
        if n % 10 == 0:
            print(n, "issuers", len(rows), "section pairs")
    pd.DataFrame(
        coverage, columns=["symbol", "filing_pairs", "sections", "errors"]
    ).to_csv(cache / "coverage.csv", index=False)
    if not rows:
        raise ValueError("No matched sections")
    tmp = cache / "expanded.tmp"
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(folder / "changes.csv")
    print("Historical SEC section pairs", len(rows))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
