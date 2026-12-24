"""Run one monitoring tick, suitable for a systemd timer."""

import hashlib
import argparse, json, sqlite3, logging
from pathlib import Path
import pandas as pd
import requests
from audit_facts import audit
from execution import Alpaca
from lifecycle import cycle, init, reconcile_all
from strategies import build
from platform_cli import research


def quotes(symbols):
    response = requests.get(
        "https://data.alpaca.markets/v2/stocks/quotes/latest",
        params={"symbols": ",".join(symbols), "feed": "iex"},
        headers=Alpaca().headers,
        timeout=15,
        allow_redirects=False,
    )
    response.raise_for_status()
    data = response.json()["quotes"]
    return parse_quotes(symbols, data, pd.Timestamp.now(tz="UTC"))


def parse_quotes(symbols, data, now):
    out = {}
    for s in symbols:
        q = data[s]
        if (
            not 0 < q["bp"] <= q["ap"] <= q["bp"] * 1.02
            or not 0 <= (now - pd.Timestamp(q["t"])).total_seconds() <= 120
        ):
            raise ValueError("Unsafe quote " + s)
        out[s] = (q["bp"] + q["ap"]) / 2
    return out


def manifest(root):
    return {
        file: hashlib.sha256((root / file).read_bytes()).hexdigest()
        for file in [
            "facts.csv",
            "prices.csv",
            "universe.csv",
            "plan.csv",
            "raw.csv",
            *[
                str(p.relative_to(root))
                for p in sorted((root / "forward").glob("*"))
                if p.is_file()
            ],
        ]
    }


def prepare(root, month):
    from discovery import prepare as discover

    report = discover(root, month)
    report["policy"] = "dynamic-v2"
    report["inputs"] = manifest(root)
    (root / "monitor.json").write_text(json.dumps(report, allow_nan=False))
    return report


def run(root, action):
    root.mkdir(exist_ok=True)
    now = pd.Timestamp.now(tz="America/New_York")
    month = now.tz_localize(None).to_period("M") - 1
    if action == "prepare":
        return prepare(root, month)
    if action == "verify-ai":
        notes = pd.DataFrame(
            [
                dict(
                    symbol="TEST",
                    source="fixture",
                    available="2020-01-01",
                    excerpt="Synthetic revenue rose while costs doubled.",
                )
            ]
        )
        return {k: len(v) for k, v in research(notes, str(month)).items()}
    api = Alpaca()
    db = sqlite3.connect(root / "cycles.sqlite")
    init(db)
    if action == "monitor":
        account = api.call("account")
        pending = reconcile_all(api, db)
        opened = api.call("orders?status=open")
        if any(o["client_order_id"] not in pending for o in opened):
            raise RuntimeError("Unknown open order")
        if (
            account["status"] != "ACTIVE"
            or account["trading_blocked"]
            or account["account_blocked"]
        ):
            raise RuntimeError("Account blocked")
        health = []
        if (root / "monitor.json").exists():
            state = json.loads((root / "monitor.json").read_text())
            health.extend(state["alerts"])
            if (
                state.get("policy") != "dynamic-v2"
                or state.get("target_offset_months") != 2
            ):
                health.append("REPREPARE_REQUIRED")
            if state["month"] != str(month):
                health.append("STALE")
            if state.get("inputs") != manifest(root):
                health.append("INPUT_DRIFT")
        else:
            health.append("NO_PLAN")
        if health:
            logging.warning("Health %s", health)
        return dict(
            health=health,
            pending=pending,
            equity=account["equity"],
            cash=account["cash"],
            open=api.call("clock")["is_open"],
        )
    saved = json.loads((root / "monitor.json").read_text())
    if saved.get("policy") != "dynamic-v2" or saved.get("target_offset_months") != 2:
        raise ValueError("Run dynamic prepare")
    if saved["inputs"] != manifest(root):
        raise ValueError("Prepared inputs changed")
    audit(root, month)
    prices = pd.read_csv(root / "prices.csv", index_col=0, float_precision="round_trip")
    prices.index = pd.PeriodIndex(prices.index, freq="M")
    plan, _, report = build(
        prices,
        pd.read_csv(root / "facts.csv", float_precision="round_trip"),
        pd.read_csv(root / "universe.csv"),
    )
    from routing import route

    from simulation import replay

    replay(root, prices, report)
    if saved.get("routes") != route(plan, report):
        raise ValueError("Routing changed. Run prepare")
    if not plan.equals(pd.read_csv(root / "plan.csv")):
        raise ValueError("Plan changed")
    if set(prices.columns) != set(pd.read_csv(root / "universe.csv").symbol) | {"SPY"}:
        raise ValueError("Price universe mismatch")
    return cycle(api, db, plan, report, quotes, enabled=action == "tick-paper")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=["prepare", "monitor", "preview", "tick-paper", "verify-ai"]
    )
    action = parser.parse_args().action
    root = Path("runtime")
    root.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        handlers=[logging.StreamHandler(), logging.FileHandler(root / "events.log")],
        format="%(asctime)s %(levelname)s %(message)s",
    )
    try:
        if action == "monitor":
            from dashboard import render

            try:
                result = run(root, action)
            except Exception as error:
                render(root, {"health": ["Monitor failed " + type(error).__name__]})
                raise
            render(root, result)
        else:
            result = run(root, action)
        logging.info("%s %s", action, result)
    except Exception as exc:
        logging.error("%s stopped: %s", action, type(exc).__name__)
        raise
