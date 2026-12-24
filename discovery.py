"""Live paper universe discovery. Snapshots are forward-only, never historical membership."""

import gzip, logging, json, re, time, os, hashlib
import pandas as pd
import numpy as np
import requests
from execution import Alpaca
from filings import extract
from strategies import build
from routing import record


def get(url, headers, params=None):
    for i in range(5):
        time.sleep(0.36)
        try:
            r = requests.get(
                url, headers=headers, params=params, timeout=45, allow_redirects=False
            )
        except (requests.Timeout, requests.ConnectionError):
            if i == 4:
                raise
        else:
            if r.status_code == 404 and "data.sec.gov/" in url:
                return None
            if r.status_code == 200:
                return r.json()
            if r.status_code not in [429, 500, 502, 503, 504]:
                r.raise_for_status()
                raise ValueError("Unexpected redirect")
            if i == 4:
                r.raise_for_status()
        time.sleep(2**i)
    raise RuntimeError("Request failed")


def cached(folder, key, fetch):
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (hashlib.sha256(key.encode()).hexdigest() + ".json.gz")
    if not path.exists():
        value = fetch()
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(
            gzip.compress(json.dumps(value, allow_nan=False).encode(), compresslevel=1)
        )
        tmp.replace(path)
    return json.loads(gzip.decompress(path.read_bytes()))


def classify(asset):
    if asset.get("class") != "us_equity" or asset.get("status") != "active":
        return "inactive or non-equity"
    if asset.get("exchange") not in {
        "NYSE",
        "NASDAQ",
        "AMEX",
        "NYSEARCA",
        "ARCA",
        "BATS",
        "IEX",
        "NYSEAMERICAN",
        "MEMX",
        "LTSE",
        "NYSE NATIONAL",
        "NYSETEXAS",
    }:
        return "unsupported exchange"
    if asset["symbol"] in ("NA", "NULL", "NAN", "SPY"):
        return "reserved identifier"
    if not asset.get("tradable") or not asset.get("fractionable"):
        return "not tradable or fractional"
    if not re.fullmatch(r"[A-Z]{1,5}(?:\.[A-Z])?", asset["symbol"]):
        return "symbol review"
    name = asset["name"].upper()
    if re.search(
        r"\b(ETF|ETN|ADR|ADS|REITS?|DEPOSITARY|DEPOSITORY|PREFERRED|WARRANTS?|UNITS?|RIGHTS?|FUND|ACQUISITION|ORDINARY|NOTES|REAL ESTATE INVESTMENT TRUST)\b",
        name,
    ):
        return "instrument review"
    if not re.search(r"\bCOMMON (STOCK|SHARES?)\b", name):
        return "unconfirmed common"
    return ""


def mapped(source):
    ids = {}
    for cik, _, symbol, exchange in source["data"]:
        if exchange and str(exchange).upper() != "OTC":
            ids.setdefault(symbol.replace("-", "."), set()).add(int(cik))
    return {s: next(iter(values)) for s, values in ids.items() if len(values) == 1}


def bars(folder, api, names, start, end, frame, adjustment):
    out = {}
    for i in range(0, len(names), 40):
        query = dict(
            symbols=",".join(names[i : i + 40]),
            timeframe=frame,
            feed="sip",
            adjustment=adjustment,
            limit=10000,
            start=str(start),
            end=str(end) + "T23:59:59Z",
        )
        while True:
            page = cached(
                folder,
                json.dumps(query),
                lambda: get(
                    "https://data.alpaca.markets/v2/stocks/bars", api.headers, query
                ),
            )
            for k, rows in (page["bars"] or {}).items():
                out.setdefault(k, []).extend(rows)
            token = page.get("next_page_token")
            if not token:
                break
            if token == query.get("page_token"):
                raise ValueError("Pagination stalled")
            query["page_token"] = token
    return out


def liquidity(rows, sessions):
    data = {b["t"][:10]: b for b in rows}
    if len(sessions) != 20 or not set(sessions) <= data.keys():
        raise ValueError("missing trading days")
    close = float(data[sessions[-1]]["c"])
    adv = float(np.mean([data[d]["v"] * data[d]["vw"] for d in sessions]))
    if not np.isfinite([close, adv]).all() or close < 5 or adv < 5e6:
        raise ValueError("price or liquidity")
    return close, adv


def cap(payload, cutoff, price):
    values = payload["facts"]["dei"]["EntityCommonStockSharesOutstanding"]["units"][
        "shares"
    ]
    rows = [
        v
        for v in values
        if v["form"] in ("10-K", "10-Q", "10-Q/A", "10-K/A")
        and pd.Timestamp(v["filed"]) + pd.Timedelta(days=1) < cutoff
        and cutoff - pd.Timedelta(days=180)
        <= pd.Timestamp(v["end"])
        <= pd.Timestamp(v["filed"])
    ]
    if not rows:
        raise ValueError("no recent shares")
    v = max(rows, key=lambda x: (x["end"], x["filed"]))
    if (
        len(
            {
                x["val"]
                for x in rows
                if x["end"] == v["end"] and x["filed"] == v["filed"]
            }
        )
        != 1
    ):
        raise ValueError("ambiguous shares")
    value = v["val"] * price
    if not np.isfinite(value) or value < 300e6:
        raise ValueError("market cap")
    return value, v["accn"]


def sic_group(code):
    n = int(code)
    if n in (6798, 6722, 6726, 6770) or not 100 <= n < 9000:
        raise ValueError("excluded SIC")
    return next(
        label
        for limit, label in [
            (1000, "agriculture"),
            (1500, "mining"),
            (1800, "construction"),
            (2000, "other"),
            (4000, "manufacturing"),
            (5000, "transport_utilities"),
            (5200, "wholesale"),
            (6000, "retail"),
            (6800, "finance_property"),
            (9000, "services"),
        ]
        if n < limit
    )


def prepare(root, month):
    contact = os.environ["SEC_USER_AGENT"]
    if "@" not in contact:
        raise ValueError("Missing SEC contact")
    headers = {"User-Agent": contact}
    api = Alpaca()
    now = pd.Timestamp.now(tz="America/New_York").tz_localize(None)
    folder = root / "discovery" / str(month)
    folder.mkdir(parents=True, exist_ok=True)
    # Refresh active assets on each run. Keep dated snapshots of observed membership.
    assets = api.call("assets?status=active&asset_class=us_equity")
    (folder / (now.strftime("%Y%m%dT%H%M%S") + ".assets.json")).write_text(
        json.dumps(assets)
    )
    ciks = mapped(
        get("https://www.sec.gov/files/company_tickers_exchange.json", headers)
    )
    excluded = {}
    pool = {}
    for a in assets:
        s = a["symbol"]
        reason = classify(a)
        if reason or s not in ciks:
            excluded[s] = reason or "missing or ambiguous CIK"
        else:
            pool[s] = ciks[s]
    if len(pool) < 250:
        raise ValueError("Incomplete discovery")
    cutoff = month.start_time
    daily = bars(
        folder,
        api,
        sorted([*pool, "SPY"]),
        (cutoff - pd.Timedelta(days=50)).date(),
        (cutoff - pd.Timedelta(days=1)).date(),
        "1Day",
        "raw",
    )
    sessions = sorted({b["t"][:10] for b in daily["SPY"]})[-20:]
    liquid = {}
    for s in pool:
        try:
            liquid[s] = liquidity(daily.get(s, []), sessions)
        except ValueError as e:
            excluded[s] = str(e)
    idx = pd.period_range(end=month, periods=120, freq="M")
    # Keep marking previous selections even after liquidity / eligibility changes.
    mark_symbols = set()
    from execution import check

    for entry in pd.period_range(end=month - 1, periods=61, freq="M"):
        path = root / "forward" / f"{entry}.csv"
        if path.exists():
            old = pd.read_csv(path, keep_default_na=False)
            check(old)
            for sleeve, g in old.groupby("sleeve"):
                if (
                    sleeve != "SPY"
                    and not (path.parent / f"{entry}-{sleeve}.json").exists()
                ):
                    mark_symbols.update(g.symbol)
    monthly = bars(
        folder,
        api,
        sorted(set(liquid) | mark_symbols | {"SPY"}),
        idx[0].start_time.date(),
        month.end_time.date(),
        "1Month",
        "all",
    )
    prices = pd.DataFrame(
        {
            k: {pd.Period(b["t"][:7], freq="M"): b["c"] for b in v}
            for k, v in monthly.items()
        }
    ).reindex(idx)
    if not (prices["SPY"] > 0).all():
        raise ValueError("Missing benchmark")
    rows = []
    facts = []
    seen = set()
    cache = root / "filings"
    cache.mkdir(exist_ok=True)
    for pos, s in enumerate(sorted(liquid, key=lambda s: (-liquid[s][1], s))):
        if pos % 100 == 0:
            logging.info("SEC screen %d of %d", pos, len(liquid))
        cik = pool[s]
        if cik in seen:
            excluded[s] = "duplicate issuer"
            continue
        if s not in prices or not (prices[s].tail(14) > 0).all():
            excluded[s] = "short history"
            continue
        price, adv = liquid[s]

        def sec(url):
            return cached(folder, url, lambda: get(url, headers))

        info = sec(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
        if not info or not info.get("sic"):
            excluded[s] = "no SIC"
            continue
        try:
            sector = sic_group(info["sic"])
        except ValueError:
            excluded[s] = "SIC review"
            continue
        payload = sec(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")
        if not payload:
            excluded[s] = "no company facts"
            continue
        if int(payload["cik"]) != cik:
            raise ValueError("CIK mismatch")
        try:
            value, acc = cap(payload, cutoff, price)
        except (KeyError, ValueError) as e:
            excluded[s] = "cap: " + str(e)
            continue
        seen.add(cik)
        row = dict(
            symbol=s,
            cik=cik,
            sector=sector,
            adv20=adv,
            market_cap=value,
            shares_source=acc,
            raw_close=price,
        )
        try:
            f = extract(payload, s, sector, cik, month, price)
            if pd.Timestamp(f["available"]) < cutoff - pd.Timedelta(days=180):
                raise ValueError("stale")
        except (ValueError, KeyError) as e:
            row["factor_status"] = str(e)
        else:
            raw = json.dumps(payload).encode()
            digest = hashlib.sha256(raw).hexdigest()
            (cache / (digest + ".json.gz")).write_bytes(
                gzip.compress(raw, compresslevel=1)
            )
            facts.append(dict(**f, sha256=digest))
            row["factor_status"] = "eligible"
        rows.append(row)
    pd.Series(excluded, name="reason", dtype=str).rename_axis("symbol").to_csv(
        folder / "exclusions.csv"
    )
    if len(rows) < 250 or len(facts) < 21:
        raise ValueError("Insufficient coverage. Inspect exclusions.")
    universe = pd.DataFrame(rows).sort_values("symbol")
    marking_prices = prices
    prices = prices[sorted([*universe.symbol, "SPY"])]
    facts = pd.DataFrame(facts)
    plan, scores, report = build(prices, facts, universe)
    report.update(discovered=len(assets), excluded=len(excluded))
    raw = universe.set_index("symbol").raw_close.to_frame().T
    for name, frame in [
        ("universe", universe),
        ("facts", facts),
        ("raw", raw),
        ("prices", prices),
        ("plan", plan),
        ("scores", scores),
    ]:
        frame.to_csv(root / (name + ".csv"), index=name in ("prices", "raw", "scores"))
    from simulation import freeze, replay

    now = pd.Timestamp.now(tz="America/New_York").tz_localize(None)
    freeze(root, plan, month, now)
    replay(root, marking_prices, report, write=True)
    record(root, plan, prices, report, now)
    universe.to_csv(folder / "membership.csv", index=False)
    try:
        from prospective import study

        logging.info(
            "Independent FCF study %s", study(root, marking_prices, facts, now)
        )
    except Exception:
        logging.exception("Research cohort unavailable")
    try:
        from alpha_shadow import shadow

        shadow(root, marking_prices, now)
    except Exception:
        logging.exception("Independent shadow unavailable")
    return report
