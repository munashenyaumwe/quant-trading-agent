"""Research features. Every snapshot precedes its signal month."""

import json

import numpy as np
import pandas as pd

from signals import revisions

TAGS = {
    "assets": "Assets",
    "debt": "LongTermDebtNoncurrent",
    "equity": "StockholdersEquity",
    "cash": "CashAndCashEquivalentsAtCarryingValue",
    "current": "AssetsCurrent",
    "payable": "LiabilitiesCurrent",
    "liabilities": "Liabilities",
    "stock": "InventoryNet",
    "ar": "AccountsReceivableNetCurrent",
    "goodwill": "Goodwill",
    "sales": "RevenueFromContractWithCustomerExcludingAssessedTax Revenues SalesRevenueNet",
    "gross": "GrossProfit",
    "operating": "OperatingIncomeLoss",
    "income": "NetIncomeLoss",
    "cfo": "NetCashProvidedByUsedInOperatingActivities",
    "capex": "PaymentsToAcquirePropertyPlantAndEquipment",
    "buybacks": "PaymentsForRepurchaseOfCommonStock",
    "dividends": "PaymentsOfDividends PaymentsOfDividendsCommonStock",
    "rd": "ResearchAndDevelopmentExpense",
    "sbc": "ShareBasedCompensation",
    "interest": "InterestExpense",
}
STOCKS = set(list(TAGS)[:10])


def observations(payload):
    data = payload["facts"]["us-gaap"]
    rows = []
    for name, tags in TAGS.items():
        for priority, tag in enumerate(tags.split()):
            for r in data.get(tag, {}).get("units", {}).get("USD", []):
                if (
                    r["form"] not in ("10-K", "10-K/A", "10-Q", "10-Q/A")
                    or r["end"] > r["filed"]
                ):
                    continue
                days = (
                    pd.Timestamp(r["end"]) - pd.Timestamp(r.get("start", r["end"]))
                ).days
                if (
                    name in STOCKS
                    and "start" not in r
                    and r["form"].startswith("10-K")
                    or (
                        name not in STOCKS
                        and 330 <= days <= 380
                        and r["form"].startswith("10-K")
                    )
                ):
                    kind = "year"
                elif name == "income" and 75 <= days <= 105:
                    kind = "quarter"
                elif name == "income" and 250 <= days <= 290:
                    kind = "nine"
                else:
                    continue
                rows.append(
                    (
                        r["filed"],
                        -priority,
                        r["end"],
                        kind,
                        name,
                        float(r["val"]),
                        r.get("start", ""),
                    )
                )
    return sorted(rows)


def fundamentals(rows, cutoff):
    years = {}
    quarters = {}
    nine = {}
    starts = {}
    for filed, _, end, kind, name, val, start in rows:
        if filed >= cutoff:
            break
        if kind == "year":
            years.setdefault(end, {})[name] = val
            if name == "income":
                starts[end] = start
        elif kind == "nine":
            nine[start] = (end, val)
        else:
            quarters[end] = val
    for end, start in starts.items():
        if end not in quarters and start in nine:
            prev, partial = nine[start]
            if 75 <= (pd.Timestamp(end) - pd.Timestamp(prev)).days <= 105:
                quarters[end] = years[end]["income"] - partial
    dates = sorted(
        d for d, x in years.items() if x.get("assets", 0) > 0 and "income" in x
    )
    out = {}
    if dates and (pd.Timestamp(cutoff) - pd.Timestamp(dates[-1])).days <= 550:
        b = years[dates[-1]]
        a = (
            years[dates[-2]]
            if len(dates) > 1
            and 330 <= (pd.Timestamp(dates[-1]) - pd.Timestamp(dates[-2])).days <= 380
            else {}
        )
        for k in [
            "income",
            "gross",
            "operating",
            "cfo",
            "cash",
            "current",
            "equity",
            "capex",
            "liabilities",
            "debt",
            "stock",
            "ar",
            "goodwill",
            "buybacks",
            "dividends",
            "rd",
            "sbc",
            "sales",
        ]:
            if k in b:
                out[k + "_assets"] = b[k] / b["assets"]
        for numerator, denom in [
            ("gross", "sales"),
            ("income", "sales"),
            ("operating", "sales"),
            ("cfo", "sales"),
            ("current", "payable"),
            ("operating", "interest"),
            ("income", "equity"),
        ]:
            if numerator in b and b.get(denom, 0) > 0:
                out[numerator + "_" + denom] = b[numerator] / b[denom]
        for k in [
            "assets",
            "sales",
            "income",
            "operating",
            "gross",
            "cfo",
            "debt",
            "equity",
            "capex",
        ]:
            if k in a and k in b and a[k] != 0:
                out[k + "_growth"] = (b[k] - a[k]) / abs(a[k])
        if "cfo" in b:
            out["cash_conversion"] = (b["cfo"] - b["income"]) / b["assets"]
            if "capex" in b:
                out["fcf_assets"] = (b["cfo"] - abs(b["capex"])) / b["assets"]
        if a:
            out["roa_change"] = out["income_assets"] - a["income"] / a["assets"]
    q = pd.Series(quarters, dtype=float).sort_index()
    if len(q) >= 13 and (pd.Timestamp(cutoff) - pd.Timestamp(q.index[-1])).days <= 150:
        q = q.tail(13)
        if (
            pd.Series(pd.to_datetime(q.index))
            .diff()
            .dt.days.iloc[1:]
            .between(75, 105)
            .all()
        ):
            diff = q.diff(4).dropna()
            sd = diff.iloc[:-1].std()
            if sd > 0:
                out["income_surprise"] = diff.iloc[-1] / sd
    return out


def optional(folder):
    frames = {}
    for key, cols in {
        "estimates": ["asof", "period"],
        "insiders": ["available", "transaction"],
        "changes": ["available"],
    }.items():
        path = folder / (key + ".csv")
        if not path.exists():
            continue
        f = pd.read_csv(path)
        for c in cols:
            f[c] = pd.to_datetime(f[c], utc=True)
        if f[cols + ["symbol"]].isna().any().any():
            raise ValueError("Missing vintage")
        if key == "insiders" and (
            (f.transaction > f.available).any()
            or f.event_id.duplicated().any()
            or not np.isfinite(f.signed_usd).all()
        ):
            raise ValueError("Invalid insider events")
        if key == "estimates" and (
            f.duplicated(["symbol", "period", "asof"]).any()
            or not np.isfinite(f.eps).all()
        ):
            raise ValueError("Invalid estimates")
        frames[key] = f
    return frames


def extras(frames, t):
    cut = t.start_time.tz_localize("UTC")
    result = {}
    if "estimates" in frames:
        result["revision30"] = revisions(frames["estimates"], cut)
    for key, days in [("insiders", 90), ("changes", 180)]:
        if key not in frames:
            continue
        f = frames[key]
        recent = f[(f.available < cut) & (f.available >= cut - pd.Timedelta(days=days))]
        if key == "insiders":
            result["insider_net"] = recent.groupby("symbol").signed_usd.sum()
        else:
            for section, g in recent.groupby("section"):
                result[section + "_change"] = (
                    g.sort_values("available").groupby("symbol").change.last()
                )
    return pd.DataFrame(result)


def panel(folder, p):
    f = pd.read_csv(folder / "audit.csv")
    f = f[f.status == "ok"].copy()
    if (
        f.duplicated(["signal", "symbol"]).any()
        or f.available.isna().any()
        or (f.available >= f.signal + "-01").any()
    ):
        raise ValueError("Invalid audit")
    frames = optional(folder)
    rows = []
    for cik, g in f.groupby("cik"):
        data = json.loads((folder / "sec" / f"{int(cik)}.json").read_bytes())
        if int(data["cik"]) != cik:
            raise ValueError("CIK mismatch")
        obs = observations(data)
        for r in g.itertuples():
            t = pd.Period(r.signal)
            rows.append(
                dict(
                    symbol=r.symbol,
                    signal=t,
                    sector=r.sector,
                    earnings_yield=r.earnings_yield,
                    roe=r.roe,
                    leverage=r.leverage,
                    **fundamentals(
                        obs, str((t.start_time - pd.Timedelta(days=1)).date())
                    ),
                )
            )
    for t, g in pd.DataFrame(rows).groupby("signal"):
        x = g.set_index("symbol").sort_index().drop(columns="signal")
        price = p.loc[: t - 1, x.index].tail(13)
        x["momentum"] = price.iloc[-2] / price.iloc[0] - 1
        x["volatility"] = price.pct_change(fill_method=None).iloc[1:].std()
        yield t, x.join(extras(frames, t)).replace([np.inf, -np.inf], np.nan)
