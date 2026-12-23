"""Historical liquidity and capitalization. Broker eligibility requires archived flags."""

import json

import numpy as np
import pandas as pd

from discovery import bars, cap


def screen(signal, rows, spy, payload, broker=None):
    cutoff = str(signal.start_time.date())
    dates = sorted({b["t"][:10] for b in spy if b["t"][:10] < cutoff})[-20:]
    if len(dates) != 20 or pd.Period(dates[-1], freq="M") != signal - 1:
        raise ValueError("Incomplete reference calendar")
    record = {
        "asof": dates[-1],
        "close": 0.0,
        "adv20": 0.0,
        "market_cap": 0.0,
        "tradable": 0,
        "basis": "activity_proxy" if broker is None else "archived",
        "reason": "missing bars",
    }
    daily = {b["t"][:10]: b for b in rows}
    if not set(dates) <= daily.keys():
        return record
    values = np.array(
        [[daily[d]["v"], daily[d]["vw"], daily[d]["c"]] for d in dates], dtype=float
    )
    if not np.isfinite(values).all() or (values <= 0).any():
        return record
    close = values[-1, 2]
    record.update(close=close, adv20=np.mean(values[:, 0] * values[:, 1]))
    try:
        value, accession = cap(payload, signal.start_time, close)
    except (KeyError, ValueError) as exc:
        record.update(reason=str(exc))
        return record
    if broker is not None and broker not in (0, 1):
        raise ValueError("Invalid archived flag")
    tradable = 1 if broker is None else int(broker)
    reason = (
        "ok"
        if tradable and close >= 5 and record["adv20"] >= 5e6
        else "price, volume or broker restriction"
    )
    record.update(
        market_cap=value, accession=accession, tradable=tradable, reason=reason
    )
    return record


def generate(folder, api, signals):
    u = pd.read_csv(folder / "members.csv", keep_default_na=False)
    flags = folder / "broker_history.csv"
    archive = None
    if flags.exists():
        archive = (
            pd.read_csv(flags)
            .set_index(["asof", "symbol"], verify_integrity=True)
            .tradable
        )
    names = sorted(set(u.symbol))
    out = []
    for i in range(0, len(names), 8):
        batch = names[i : i + 8]
        daily = bars(
            folder / "cache",
            api,
            [*batch, "SPY"],
            (signals[0] - 2).start_time.date(),
            (signals[-1] - 1).end_time.date(),
            "1Day",
            "raw",
        )
        for m in u[u.symbol.isin(batch)].itertuples():
            path = folder / "sec" / f"{int(m.cik)}.json"
            payload = json.loads(path.read_bytes()) if path.exists() else {}
            if payload and int(payload["cik"]) != m.cik:
                raise ValueError("SEC issuer mismatch")
            for t in signals:
                if pd.Timestamp(m.start) >= t.start_time or (
                    m.end and pd.Timestamp(m.end) < t.start_time
                ):
                    continue
                flag = None
                if archive is not None:
                    date = max(
                        b["t"][:10]
                        for b in daily["SPY"]
                        if b["t"][:10] < str(t.start_time.date())
                    )
                    flag = archive.loc[(date, m.symbol)]
                out.append(
                    dict(
                        signal=str(t),
                        symbol=m.symbol,
                        **screen(
                            t, daily.get(m.symbol, []), daily["SPY"], payload, flag
                        ),
                    )
                )
        print(f"Screened {min(i + 8, len(names))}/{len(names)}", flush=True)
    path = folder / "eligibility.csv"
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(out).to_csv(tmp, index=False)
    tmp.replace(path)
