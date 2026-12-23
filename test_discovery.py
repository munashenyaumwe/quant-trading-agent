import tempfile, unittest, os
from unittest.mock import patch
from pathlib import Path
import numpy as np
import pandas as pd
from discovery import classify, liquidity, cap, mapped, sic_group, cached
from strategies import build
from test_platform import fixture
from operations import prepare
from audit_facts import audit


def stock(symbol):
    return dict(
        symbol=symbol,
        status="active",
        exchange="NYSE",
        tradable=True,
        fractionable=True,
        name="Example Common Stock",
        **{"class": "us_equity"},
    )


class Discovery(unittest.TestCase):
    def test_class(self):
        self.assertFalse(classify(stock("ABC")))
        for change in [
            dict(exchange="OTC"),
            dict(fractionable=False),
            dict(tradable=False),
            dict(name="ETF Common Stock"),
            dict(name="Preferred Stock"),
            dict(name="ADR"),
            dict(name="REIT Common Stock"),
        ]:
            self.assertTrue(classify(dict(stock("ABC"), **change)))
        with self.assertRaises(ValueError):
            sic_group(6798)
        self.assertFalse(
            mapped({"data": [[1, "A", "A", "NYSE"], [2, "B", "A", "NYSE"]]})
        )

    def test_history(self):
        p, f = fixture()
        p.iloc[:-14, 0] = np.nan
        _, scores, report = build(p, f.iloc[1:], f)
        self.assertTrue(np.isfinite(scores.loc["AAA", "momentum"]))
        self.assertTrue(scores.loc["AAA", ["ml", "factor", "ensemble"]].isna().all())
        self.assertEqual(report["coverage"]["ml"], 44)

    def test_limits(self):
        rows = [dict(t=str(i), v=1000000, vw=5, c=5) for i in range(20)]
        dates = [r["t"] for r in rows]
        self.assertEqual(liquidity(rows, dates), (5, 5e6))
        with self.assertRaises(ValueError):
            liquidity(rows[:-1], dates)
        row = dict(
            form="10-Q", filed="2026-11-01", end="2026-09-30", val=60000000, accn="A"
        )
        payload = {
            "facts": {
                "dei": {
                    "EntityCommonStockSharesOutstanding": {"units": {"shares": [row]}}
                }
            }
        }
        with self.assertRaises(ValueError):
            cap(payload, pd.Timestamp("2026-11-01"), 5)
        self.assertEqual(cap(payload, pd.Timestamp("2026-12-01"), 5)[0], 300e6)
        with self.assertRaises(ValueError):
            cap(payload, pd.Timestamp("2026-12-01"), 4)

    @patch.dict(os.environ, SEC_USER_AGENT="test@example.org")
    def test_full(self):
        names = ["X" + chr(65 + i // 26) + chr(65 + i % 26) for i in range(260)]
        month = pd.Period("2026-11")
        rng = np.random.default_rng(2026)

        def fetch(url, headers):
            if "tickers" in url:
                return {"data": [[i, "X", s, "NYSE"] for i, s in enumerate(names, 1)]}
            cik = int(url[-15:-5])
            if "submissions" in url:
                return {"sic": [1010, 2100, 4100, 5100, 6100][cik % 5]}
            v = dict(
                end="2026-06-30",
                filed="2026-08-01",
                form="10-K",
                val=100000000,
                accn="x",
            )
            tags = {}
            for tag in [
                "Assets",
                "StockholdersEquity",
                "NetIncomeLoss",
                "EarningsPerShareDiluted",
            ]:
                fact = dict(v, val=cik + 1)
                if tag in ["NetIncomeLoss", "EarningsPerShareDiluted"]:
                    fact["start"] = "2025-07-01"
                tags[tag] = {
                    "units": {
                        "USD/shares" if tag.startswith("Earnings") else "USD": [fact]
                    }
                }
            if cik == 1:
                del tags["NetIncomeLoss"]
            return dict(
                cik=cik,
                facts={
                    "us-gaap": tags,
                    "dei": {
                        "EntityCommonStockSharesOutstanding": {"units": {"shares": [v]}}
                    },
                },
            )

        def bars(folder, api, symbols, start, end, frame, adjustment):
            if frame == "1Day":
                return {
                    s: [
                        dict(t=str(t.date()), v=1e6, c=10, vw=10)
                        for t in pd.date_range("2026-10-01", periods=20)
                    ]
                    for s in symbols
                }
            return {
                s: [
                    dict(t=str(m), c=float(v))
                    for m, v in zip(
                        pd.period_range(end=month, periods=120, freq="M"),
                        np.exp(rng.normal(0, 0.04, 120).cumsum()),
                    )
                ]
                for s in symbols
            }

        with (
            tempfile.TemporaryDirectory() as d,
            patch("discovery.Alpaca") as api,
            patch("discovery.get", fetch),
            patch("discovery.bars", bars),
        ):
            api.return_value.call.return_value = [stock(s) for s in names]
            root = Path(d)
            report = prepare(root, month)
            self.assertEqual(report["coverage"]["factor"], 259)
            self.assertEqual(report["coverage"]["momentum"], 260)
            self.assertEqual(audit(root, month), 259)
            self.assertEqual(cached(root, "a", lambda: 1), cached(root, "a", lambda: 2))
