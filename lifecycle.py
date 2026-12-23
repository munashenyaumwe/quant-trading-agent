"""Persistent, paper-only target transitions. One worker per dedicated account."""

import json, os
from decimal import Decimal as D, ROUND_DOWN
import pandas as pd
from execution import check


def number(x):
    v = D(str(x))
    if not v.is_finite() or v < 0:
        raise ValueError("Invalid broker amount")
    return v


def holdings(api):
    return {
        p["symbol"]: number(p["qty"]) for p in api.call("positions") if number(p["qty"])
    }


def init(db):
    db.executescript("""
    CREATE TABLE IF NOT EXISTS cycles(month TEXT PRIMARY KEY,plan TEXT,phase TEXT,account TEXT);
    CREATE TABLE IF NOT EXISTS intents(key TEXT PRIMARY KEY,month TEXT, payload TEXT,state TEXT,filled TEXT);
    """)


def reconcile_all(api, db):
    expected = {}
    pending = []
    for key, payload, state, qty in db.execute(
        "SELECT key,payload,state,filled FROM intents ORDER BY rowid"
    ).fetchall():
        o = json.loads(payload)
        if state == "ready":
            continue
        if state != "filled":
            actual = api.call("orders:by_client_order_id?client_order_id=" + key)
            if not actual:
                raise RuntimeError("Unresolved submission " + key)
            if any(actual[k] != o[k] for k in ("side", "symbol", "client_order_id")):
                raise ValueError("Order mismatch")
            qty = actual["filled_qty"]
            state = actual["status"]
            with db:
                db.execute(
                    "UPDATE intents SET state=?,filled=? WHERE key=?", (state, qty, key)
                )
            if state in ("new", "accepted", "pending_new", "partially_filled"):
                pending.append(key)
            elif state != "filled":
                raise RuntimeError("Review terminal order " + key)
        k = o["symbol"]
        expected[k] = expected.get(k, D(0)) + number(qty) * (
            1 if o["side"] == "buy" else -1
        )
    positions = holdings(api)
    if any(
        abs(expected.get(k, 0) - positions.get(k, 0)) > D("0.00000001")
        for k in set(expected) | set(positions)
    ):
        raise ValueError("Holdings drift or fill in flight")
    return pending


def diffs(target, positions, marks, cash):
    sells = {}
    buys = {}
    for s in sorted(set(target) | set(positions)):
        held = positions.get(s, D(0))
        value = number(target.get(s, 0)) / 100
        price = number(marks[s])
        if price == 0:
            raise ValueError("Missing price")
        diff = value - held * price
        if diff >= 1:
            buys[s] = diff.quantize(D(".01"), rounding=ROUND_DOWN)
        elif diff <= -1 or (held and value == 0):
            qty = (
                held
                if not value
                else (-diff / price).quantize(D(".000000001"), rounding=ROUND_DOWN)
            )
            if qty:
                sells[s] = min(held, qty)
    ratio = min(D(1), number(cash) / sum(buys.values())) if buys else D(1)
    return sells, {
        s: (v * ratio).quantize(D(".01"), rounding=ROUND_DOWN)
        for s, v in buys.items()
        if v * ratio >= 1
    }


def cycle(api, db, plan, report, quotes, enabled=False):
    init(db)
    check(plan)
    month = report["month"]
    clock = api.call("clock")
    account = api.call("account")
    if (
        account["status"] != "ACTIVE"
        or account["account_blocked"]
        or account["trading_blocked"]
    ):
        raise ValueError("Account blocked")
    if str(pd.Period(clock["timestamp"][:7], freq="M") - 1) != month:
        raise ValueError("Stale month")
    prior = db.execute(
        "SELECT month,plan,phase,account FROM cycles ORDER BY month DESC LIMIT 1"
    ).fetchone()
    if prior and prior[3] != account["id"]:
        raise ValueError("Account changed")
    if reconcile_all(api, db):
        return "waiting for fills"
    if api.call("orders?status=open"):
        raise ValueError("Untracked open orders")
    snapshot = plan.to_json(orient="records")
    if prior and prior[0] == month:
        if prior[1] != snapshot:
            raise ValueError("Targets changed during cycle")
        phase = prior[2]
        if phase == "done":
            return phase
    else:
        if prior and prior[2] != "done":
            raise ValueError("Previous cycle unfinished")
        phase = "sell"
    if report["alerts"] or any(
        number(abs(x["drawdown_p05"])) > D(".60") for x in report["risk"].values()
    ):
        raise ValueError("Model or risk alert")
    if not clock["is_open"]:
        return "closed"
    positions = holdings(api)
    targets = plan.groupby("symbol").cents.sum().to_dict()
    symbols = sorted(set(positions) | set(targets))
    cash = number(account["cash"])
    if not prior and cash < 100000:
        raise ValueError("Initial cash below test budget")
    marks = quotes(symbols)
    equity = cash + sum(q * number(marks[k]) for k, q in positions.items())
    scale = min(D(1), equity / 100000)
    sells, buys = diffs(
        {k: D(v) * scale for k, v in targets.items()}, positions, marks, cash
    )
    if not enabled:
        return {"sell": sells, "buy_before_proceeds": buys}
    if not prior or prior[0] != month:
        with db:
            db.execute(
                "INSERT INTO cycles VALUES(?,?,?,?)",
                (month, snapshot, phase, account["id"]),
            )
    prefix = f"cycle-{month}-{phase}-"
    existing = db.execute(
        "SELECT COUNT(*) FROM intents WHERE key LIKE ?", (prefix + "%",)
    ).fetchone()[0]
    legs = sells if phase == "sell" else buys
    if not existing:
        with db:
            for s, v in legs.items():
                asset = api.call("assets/" + s)
                if (
                    not asset["tradable"]
                    or not asset["fractionable"]
                    or asset["status"] != "active"
                ):
                    raise ValueError(s)
                key = prefix + s
                body = dict(
                    symbol=s,
                    side=phase,
                    type="market",
                    time_in_force="day",
                    client_order_id=key,
                )
                body["qty" if phase == "sell" else "notional"] = format(v, "f")
                db.execute(
                    "INSERT INTO intents VALUES(?,?,?,?,?)",
                    (key, month, json.dumps(body), "ready", "0"),
                )
    ready = db.execute(
        "SELECT key,payload FROM intents WHERE month=? AND state='ready'", (month,)
    ).fetchall()
    if existing and ready:
        raise RuntimeError("Interrupted batch. Review unsent intents before recovery")
    if not ready:
        next_phase = "buy" if phase == "sell" else "done"
        with db:
            db.execute("UPDATE cycles SET phase=? WHERE month=?", (next_phase, month))
        return next_phase
    if (
        phase == "buy"
        and sum(number(json.loads(p)["notional"]) for _, p in ready) > cash
    ):
        raise ValueError("Cash changed")
    for key, p in ready:
        if os.getenv("PAPER_KILL_SWITCH") or not api.call("clock")["is_open"]:
            raise RuntimeError("Dispatch stopped")
        if api.call("orders:by_client_order_id?client_order_id=" + key):
            raise ValueError("Duplicate client ID")
        with db:
            if (
                db.execute(
                    "UPDATE intents SET state='unknown' WHERE key=? AND state='ready'",
                    (key,),
                ).rowcount
                != 1
            ):
                raise RuntimeError("Concurrent worker")
        result = api.call("orders", json.loads(p))
        if result["status"] not in (
            "new",
            "pending_new",
            "accepted",
            "partially_filled",
            "filled",
        ):
            raise RuntimeError("Order halted")
    return "submitted " + phase
