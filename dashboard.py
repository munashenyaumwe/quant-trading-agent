"""Local-only monitor with daily paper equity observations."""

import csv
import json
import os
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from tempfile import NamedTemporaryFile


def save(path, text):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        f.write(text)
    os.replace(f.name, path)


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def records(path):
    if path.exists():
        with path.open() as f:
            yield from csv.DictReader(f)


def chart(series):
    if len(series) < 2:
        return "<p>Waiting for another UTC day</p>"
    low = min(series)
    span = max(series) - low or 1
    points = " ".join(
        f"{600 * i / (len(series) - 1):.1f},{84 - 78 * (v - low) / span:.1f}"
        for i, v in enumerate(series)
    )
    return f'<svg viewBox="0 0 600 90"><polyline fill="none" stroke="#098579" stroke-width="2" points="{points}"/></svg>'


def render(root, result):
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    history = root / "paper_daily.json"
    daily = read(history)
    alerts = list(result["health"])
    if "equity" in result:
        daily[stamp[:10]] = float(result["equity"])
        daily = dict(sorted(daily.items())[-730:])
        save(history, json.dumps(daily))
    state = read(root / "monitor.json")
    summary = [
        stamp,
        "Paper equity $"
        + str(result.get("equity", "—"))
        + " · Cash $"
        + str(result.get("cash", "—")),
    ]
    stats = {}
    for row in records(root / "forward_returns.csv"):
        stats.setdefault(row["sleeve"], []).append(row)
    lines = []
    for name, route in state.get("routes", {}).items():
        rows = stats.get(name, [])
        growth = 1.0
        for row in rows:
            if row["status"] != "marked":
                alerts.append(name + " missing mark " + row["entry"])
                growth = None
                break
            growth *= 1 + float(row["net"])
        performance = (
            f"{growth - 1:+.2%} over {len(rows)} months"
            if rows and growth is not None
            else "unavailable"
        )
        lines.append(f"{name} · {route} · {performance}")
    summary.append(" / ".join(alerts) or "No monitor alerts")
    summary.extend(lines)
    audit = list(records(root / "validation/index_audit.csv"))
    if audit:
        summary.append(
            f"Research · {sum(r['status'] == 'review' for r in audit)} of {len(audit)} holdings need review"
        )
    save(root / "dashboard.txt", "\n".join(summary))

    def table(path):
        body = ""
        for row in records(path):
            cells = [
                row.get("scenario", row.get("start", "")),
                row["strategy"],
                f"{float(row['cagr']):.2%}",
                f"{float(row['sharpe']):.2f}",
                f"{float(row['max_drawdown']):.2%}",
            ]
            body += (
                "<tr>" + "".join("<td>" + escape(x) + "</td>" for x in cells) + "</tr>"
            )
        return (
            "<table><tr><th>Case / start</th><th>Strategy</th><th>CAGR</th><th>Sharpe</th><th>Drawdown</th></tr>"
            + body
            + "</table>"
            if body
            else "<p>Awaiting validation</p>"
        )

    save(
        root / "dashboard.html",
        f"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>Quant · Paper monitor</title><style>body{{background:#eef4f3;color:#163a40;font:16px/1.55 system-ui;margin:auto;max-width:840px;padding:4%}}section,header{{background:white;padding:4%;border-radius:18px;margin-bottom:20px;overflow:auto}}header{{background:#103941;color:white}}h2{{font-size:19px}}table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}td,th{{text-align:left;border-bottom:1px solid #dae5e6;padding:8px}}</style>
<header>ACCOUNT MONITOR · {stamp}<h2>{escape(summary[1])}</h2>{escape(summary[2])}</header>
<section><h2>Paper equity · latest daily observations</h2>{chart(list(daily.values()))}Balances include cash flows. Check the timestamp for freshness.</section>
<section><h2>Routes and simulated forward returns</h2>{"<br>".join(map(escape, lines)) or "No plan"}</section>
<section><h2>Research · industry portfolios</h2>{table(root / "validation/decades_metrics.csv")}</section>
<section><h2>Research · index constituents</h2>Assumed returns apply to unresolved holdings only. These are sensitivity tests.
{table(root / "validation/index_metrics.csv")}</section>""",
    )


if __name__ == "__main__":
    root = Path("runtime")
    root.mkdir(exist_ok=True)
    if not (root / "dashboard.txt").exists():
        render(root, {"health": ["Awaiting first successful paper monitor"]})
    print((root / "dashboard.txt").read_text())
