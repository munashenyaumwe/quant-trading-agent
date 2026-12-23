"""Build filing-vintage ratios from SEC Company Facts and unadjusted closes."""

import os, time, hashlib
import pandas as pd
import requests


def extract(payload, symbol, sector, cik, month, raw_price):
    if int(payload["cik"]) != int(cik):
        raise ValueError("CIK mismatch")
    cutoff = month.start_time
    data = payload["facts"]["us-gaap"]

    def records(tag, unit="USD"):
        return [
            v
            for v in data.get(tag, {}).get("units", {}).get(unit, [])
            if v["form"] in ("10-Q", "10-K", "10-Q/A", "10-K/A")
            and pd.Timestamp(v["filed"]) + pd.Timedelta(days=1) < cutoff
            and v["end"] <= v["filed"]
        ]

    def latest(rows):
        if not rows:
            raise ValueError("Missing filing for " + symbol)
        return max(rows, key=lambda v: (v["end"], v["filed"], v["accn"]))

    a = latest(records("Assets"))

    def same(v):
        return v["accn"] == a["accn"] and v["end"] == a["end"]

    def value(tag):
        values = {v["val"] for v in records(tag) if same(v) and "start" not in v}
        if len(values) > 1:
            raise ValueError(f"{symbol}: ambiguous {tag}")
        return next(iter(values), None)

    eq = value("StockholdersEquity")
    method = "direct"
    if eq is None:
        combined = value(
            "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"
        )
        minority = value("MinorityInterest")
        if combined is None or minority is None:
            raise ValueError(f"{symbol}: cannot verify parent equity at {a['accn']}")
        eq = combined - minority
        method = "consolidated_minus_minority"
    if eq <= 0 or raw_price <= 0 or a["val"] <= 0:
        raise ValueError("Invalid denominator")
    sources = {a["accn"]}
    dates = [a["filed"]]

    def days(v):
        return (pd.Timestamp(v["end"]) - pd.Timestamp(v["start"])).days + 1

    def trailing(tag, unit):
        rows = [v for v in records(tag, unit) if "start" in v]
        if tag == "NetIncomeLoss":

            def identity(v):
                return (v["accn"], v.get("start"), v["end"])

            direct = {identity(v) for v in rows}
            minority = {
                identity(v): v["val"]
                for v in records("NetIncomeLossAttributableToNoncontrollingInterest")
            }
            for v in records("ProfitLoss"):
                key = identity(v)
                if "start" in v and key not in direct and key in minority:
                    rows.append(dict(v, val=v["val"] - minority[key]))
        candidates = [v for v in rows if same(v)]
        if not candidates:
            raise ValueError(f"{symbol}: missing {tag} at {a['accn']}")
        now = max(candidates, key=days)
        if 350 <= days(now) <= 380:
            return now["val"]
        annual = latest(
            [
                v
                for v in rows
                if 350 <= days(v) <= 380
                and pd.Timestamp(v["end"]) + pd.Timedelta(days=1)
                == pd.Timestamp(now["start"])
            ]
        )
        prior = latest(
            [
                v
                for v in rows
                if v["start"] == annual["start"] and abs(days(v) - days(now)) <= 8
            ]
        )
        sources.update([annual["accn"], prior["accn"]])
        dates.extend([annual["filed"], prior["filed"]])
        return annual["val"] + now["val"] - prior["val"]

    income = trailing("NetIncomeLoss", "USD")
    eps = trailing("EarningsPerShareDiluted", "USD/shares")
    return dict(
        symbol=symbol,
        sector=sector,
        cik=int(cik),
        period=a["end"],
        available=str((pd.Timestamp(max(dates)) + pd.Timedelta(days=1)).date()),
        accessions="|".join(sorted(sources)),
        equity_method=method,
        roe=income / eq,
        leverage=a["val"] / eq,
        earnings_yield=eps / raw_price,
        raw_close=raw_price,
    )


def refresh(root, month, raw, exclusions=None):
    contact = os.environ["SEC_USER_AGENT"]
    if "@" not in contact:
        raise ValueError("Set SEC_USER_AGENT with a real contact email")
    cache = root / "filings"
    cache.mkdir(exist_ok=True)
    rows = []
    for rec in pd.read_csv(root / "universe.csv").itertuples():
        if exclusions is not None and rec.symbol in exclusions:
            continue
        cik = int(rec.cik)
        for attempt in range(4):
            time.sleep(0.3 * 2**attempt)
            response = requests.get(
                f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json",
                headers={"User-Agent": contact},
                timeout=35,
            )
            if response.status_code not in [429, 500, 502, 503, 504]:
                break
        if exclusions is not None and response.status_code == 404:
            exclusions[rec.symbol] = "SEC: company facts unavailable"
            continue
        response.raise_for_status()
        digest = hashlib.sha256(response.content).hexdigest()
        (cache / (digest + ".json")).write_bytes(response.content)
        payload = response.json()
        if int(payload["cik"]) != cik:
            raise ValueError("CIK mismatch")
        try:
            row = extract(
                payload, rec.symbol, rec.sector, cik, month, float(raw[rec.symbol])
            )
            if pd.Timestamp(row["available"]) < month.start_time - pd.Timedelta(
                days=180
            ):
                raise ValueError("stale filing")
        except (ValueError, KeyError) as err:
            if exclusions is None:
                raise
            exclusions[rec.symbol] = "SEC: " + str(err)
            continue
        rows.append(dict(**row, sha256=digest))
    return pd.DataFrame(rows)
