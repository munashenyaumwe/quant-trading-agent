"""Collect comparable EDGAR narrative sections without retaining raw HTML."""

import html
import json
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests

from disclosures import analyze


def get(url):
    agent = os.environ["SEC_USER_AGENT"]
    if "@" not in agent:
        raise ValueError("SEC contact required")
    time.sleep(0.4)
    with requests.get(
        url,
        headers={"User-Agent": agent},
        stream=True,
        timeout=45,
        allow_redirects=False,
    ) as r:
        if r.status_code != 200:
            raise RuntimeError(f"SEC HTTP {r.status_code}")
        body = bytearray()
        for chunk in r.iter_content(65536):
            body.extend(chunk)
            if len(body) > 16000000:
                raise ValueError("Oversize filing")
        return body.decode("utf-8", errors="replace")


def sections(document, form):
    text = re.sub(r"(?is)<(script|style|ix:header)\b[^>]*>.*?</\1>", " ", document)
    text = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", text)).split())
    patterns = {"risk": ("1a", "risk factors", "1b|2" if form == "10-K" else "2")}
    patterns["mda"] = (
        ("7", "management", "7a|8") if form == "10-K" else ("2", "management", "3|4")
    )
    for name, (item, title, end) in patterns.items():
        starts = list(
            re.finditer(rf"\bitem\s*{item}\b[\s.:-]*{title}", text, re.IGNORECASE)
        )
        candidates = []
        for start in starts:
            rest = text[start.end() :]
            stop = re.search(rf"\bitem\s*(?:{end})\b\s*[.:-]", rest, re.IGNORECASE)
            if stop and 800 <= stop.start() <= 125000:
                candidates.append(text[start.start() : start.end() + stop.start()])
        if candidates:
            yield name, max(candidates, key=len)


def collect(folder, signal, limit=12):
    cutoff = pd.Period(signal).start_time.tz_localize("UTC")
    dest = folder / "lab/edgar"
    dest.mkdir(parents=True, exist_ok=True)
    records = []
    for issuer in (
        pd.read_csv(folder / "members.csv")
        .drop_duplicates("cik")
        .head(limit)
        .itertuples()
    ):
        cik = int(issuer.cik)
        profile = json.loads(get(f"https://data.sec.gov/submissions/CIK{cik:010}.json"))
        if int(profile["cik"]) != cik:
            raise ValueError("Wrong SEC issuer")
        recent = pd.DataFrame(profile["filings"]["recent"])
        recent = recent[recent.form.isin(["10-K", "10-Q"])].copy()
        recent["public"] = pd.to_datetime(recent.acceptanceDateTime, utc=True)
        recent = recent[recent.public < cutoff].sort_values("public", ascending=False)
        for form, g in recent.groupby("form"):
            if len(g) < 2:
                continue
            date = pd.Timestamp(g.iloc[0].reportDate)
            prior = g[(date - pd.to_datetime(g.reportDate)).dt.days.between(330, 380)]
            if prior.empty:
                continue
            for f in (g.iloc[0], prior.iloc[0]):
                acc = f.accessionNumber
                if not re.fullmatch(r"\d{10}-\d{2}-\d{6}", acc) or not re.fullmatch(
                    r"[\w.-]+\.html?", f.primaryDocument, re.IGNORECASE
                ):
                    continue
                url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{f.primaryDocument}"
                cache = dest / (acc + ".json")
                if not cache.exists():
                    data = dict(sections(get(url), form))
                    tmp = cache.with_suffix(".tmp")
                    tmp.write_text(json.dumps(data))
                    tmp.replace(cache)
                for section, body in json.loads(cache.read_text()).items():
                    records.append(
                        [
                            cik,
                            issuer.symbol,
                            form,
                            "FY" if form == "10-K" else f"ending-{date.month}",
                            section,
                            acc,
                            f.public.isoformat(),
                            body,
                            url,
                        ]
                    )
    if not records:
        raise ValueError("No SEC sections parsed")
    frame = pd.DataFrame(
        records,
        columns=[
            "cik",
            "symbol",
            "form",
            "fiscal_quarter",
            "section",
            "accession",
            "available",
            "text",
            "url",
        ],
    )
    frame.to_csv(dest / "sections.csv", index=False)
    print("SEC sections", len(frame), "comparable pairs", len(analyze(dest, signal)))


if __name__ == "__main__":
    collect(Path(sys.argv[1]), sys.argv[2])
