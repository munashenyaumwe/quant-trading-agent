"""Paper-only initial deployment. No live endpoint, leverage or automatic resubmits."""

import os, time
import numpy as np
import pandas as pd
import requests


class Alpaca:
    def __init__(self):
        self.headers = {
            "APCA-API-KEY-ID": os.environ["APCA_PAPER_KEY"],
            "APCA-API-SECRET-KEY": os.environ["APCA_PAPER_SECRET"],
        }

    def call(self, path, body=None):
        for attempt in range(3):
            try:
                r = requests.request(
                    "POST" if body else "GET",
                    "https://paper-api.alpaca.markets/v2/" + path,
                    headers=self.headers,
                    json=body,
                    timeout=12,
                    allow_redirects=False,
                )
                if r.status_code == 404 and path.startswith("orders:"):
                    return None
                if r.status_code == 429 or r.status_code >= 500:
                    raise requests.ConnectionError("temporary error")
                if not 200 <= r.status_code < 300:
                    raise RuntimeError(f"Broker HTTP {r.status_code}")
                return r.json()
            except (requests.ConnectionError, requests.Timeout):
                if body or attempt == 2:
                    raise
                time.sleep(2**attempt)


def check(plan):
    if (
        set(plan.sleeve) != {"ml", "momentum", "factor", "ensemble", "SPY"}
        or plan.duplicated(["sleeve", "symbol"]).any()
    ):
        raise ValueError("Wrong sleeves")
    if (
        not plan.symbol.str.fullmatch("[A-Z]{1,5}([.][A-Z])?").all()
        or not pd.api.types.is_integer_dtype(plan.cents)
        or (plan.cents < 100).any()
    ):
        raise ValueError("Invalid order")
    for name, g in plan.groupby("sleeve"):
        if g.cents.sum() != 2000000:
            raise ValueError("Wrong budget")
        if name == "SPY":
            if list(g.symbol) != ["SPY"]:
                raise ValueError("Wrong benchmark")
        elif len(g) != 20 or g.cents.max() > 160000 or "SPY" in set(g.symbol):
            raise ValueError("Risk limit")


def deploy(plan, month, broker, db):
    check(plan)
    clock = broker.call("clock")
    if (
        not clock["is_open"]
        or str(pd.Period(clock["timestamp"][:7], freq="M") - 1) != month
    ):
        raise ValueError("Closed or stale")
    account = broker.call("account")
    if (
        account["status"] != "ACTIVE"
        or account["trading_blocked"]
        or account["account_blocked"]
        or not float(account["cash"]) >= 100000
    ):
        raise ValueError("Account blocked or insufficient cash")
    if broker.call("positions") or broker.call("orders?status=open"):
        raise ValueError("Requires empty account")
    orders = []
    for symbol, cents in plan.groupby("symbol").cents.sum().items():
        asset = broker.call("assets/" + symbol)
        if (
            asset["status"] != "active"
            or not asset["tradable"]
            or not asset["fractionable"]
        ):
            raise ValueError(symbol)
        key = f"quant-{month}-{symbol}"
        if broker.call("orders:by_client_order_id?client_order_id=" + key):
            raise ValueError("Prior order")
        orders.append(
            dict(
                symbol=symbol,
                side="buy",
                type="market",
                notional=f"{cents / 100:.2f}",
                time_in_force="day",
                client_order_id=key,
            )
        )
    with db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS journal (key TEXT PRIMARY KEY, symbol TEXT, status TEXT)"
        )
        db.executemany(
            "INSERT INTO journal VALUES (?,?,?)",
            [(o["client_order_id"], o["symbol"], "planned") for o in orders],
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS targets (sleeve TEXT,symbol TEXT,cents INTEGER)"
        )
        db.executemany(
            "INSERT INTO targets VALUES (?,?,?)",
            plan.itertuples(index=False, name=None),
        )
    for o in orders:
        if not broker.call("clock")["is_open"]:
            raise RuntimeError("Market closed during batch")
        key = o["client_order_id"]
        with db:
            db.execute("UPDATE journal SET status='unknown' WHERE key=?", (key,))
        result = broker.call("orders", o)
        with db:
            db.execute(
                "UPDATE journal SET status=? WHERE key=?", (result["status"], key)
            )
        if result["status"] not in (
            "accepted",
            "new",
            "pending_new",
            "filled",
            "partially_filled",
        ):
            raise RuntimeError("Submission halted")


def reconcile(broker, db):
    plan = pd.read_sql_query("SELECT * FROM targets", db)
    check(plan)
    holdings = {
        p["symbol"]: (float(p["qty"]), float(p["current_price"]))
        for p in broker.call("positions")
    }
    if set(holdings) - set(plan.symbol):
        raise ValueError("Unexpected broker holdings")
    rows = []
    for key, symbol in db.execute("SELECT key,symbol FROM journal").fetchall():
        order = broker.call("orders:by_client_order_id?client_order_id=" + key)
        qty, mark = holdings.get(symbol, (0.0, 0.0))
        filled = float(order["filled_qty"]) if order else 0.0
        avg = float(order["filled_avg_price"] or 0) if order else 0.0
        state = order["status"] if order else "missing"
        if order and (order["symbol"] != symbol or order["side"] != "buy"):
            raise ValueError("Order mismatch")
        if abs(qty - filled) > 1e-6 or not np.isfinite([qty, filled, avg, mark]).all():
            raise ValueError("Position mismatch " + symbol)
        group = plan[plan.symbol == symbol]
        total = group.cents.sum()
        if state == "filled" and abs(total / 100 - filled * avg) > 0.05:
            raise ValueError("Cost mismatch")
        for row in group.itertuples():
            q = filled * row.cents / total
            rows.append((row.sleeve, symbol, state, q, q * avg, q * (mark - avg)))
        with db:
            db.execute("UPDATE journal SET status=? WHERE key=?", (state, key))
    return pd.DataFrame(
        rows, columns=["sleeve", "symbol", "state", "qty", "cost", "pnl"]
    )
