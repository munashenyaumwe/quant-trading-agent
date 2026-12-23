import unittest, sqlite3
import pandas as pd
from lifecycle import cycle
from operations import parse_quotes
from filings import extract
from test_platform import fixture
from strategies import build


class Sandbox:
    def __init__(self):
        self.month = "2026-12"
        self.orders = {}
        self.qty = {}
        self.cash = 100000

    def call(self, path, body=None):
        if path == "account":
            return dict(
                id="test",
                cash=self.cash,
                status="ACTIVE",
                account_blocked=False,
                trading_blocked=False,
            )
        if path == "clock":
            return dict(is_open=True, timestamp=self.month + "-10")
        if path == "positions":
            return [dict(symbol=s, qty=q) for s, q in self.qty.items()]
        if path.startswith("assets/"):
            return dict(status="active", fractionable=True, tradable=True)
        if path.startswith("orders:"):
            return self.orders.get(path.split("=")[1])
        if path.startswith("orders?"):
            return []
        if path != "orders":
            raise AssertionError(path)
        key = body["client_order_id"]
        s = body["symbol"]
        assert key not in self.orders
        q = (
            float(body["notional"]) / 100
            if body["side"] == "buy"
            else -float(body["qty"])
        )
        self.cash -= q * 100
        self.qty[s] = self.qty.get(s, 0) + q
        self.orders[key] = dict(**body, status="filled", filled_qty=abs(q))
        return self.orders[key]


class Operations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan, _, cls.report = build(*fixture())

    def setUp(self):
        self.api = Sandbox()
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.r = dict(
            self.report,
            alerts=[],
            risk={k: {"drawdown_p05": -0.1} for k in self.report["risk"]},
        )

    def tick(self, plan=None):
        return cycle(
            self.api,
            self.db,
            self.plan if plan is None else plan,
            self.r,
            lambda names: dict.fromkeys(names, 100),
            True,
        )

    def test_two_months(self):
        for _ in range(5):
            self.tick()
        n = len(self.api.orders)
        self.assertEqual(self.tick(), "done")
        self.assertEqual(len(self.api.orders), n)
        self.api.month = "2027-01"
        self.r["month"] = "2026-12"
        new = self.plan.replace({self.plan.symbol.iloc[0]: "ZZZ"})
        self.assertEqual(self.tick(new), "submitted sell")
        for _ in range(5):
            self.tick(new)
        self.assertGreater(self.api.qty["ZZZ"], 0)
        self.assertAlmostEqual(self.api.cash, 40000, places=1)
        self.assertEqual(self.tick(new), "done")

    def test_isolation(self):
        self.r["alerts"] = ["lightgbm negative recent IC", "xgboost negative recent IC"]
        self.r["risk"]["factor"]["drawdown_p05"] = -0.65
        for _ in range(5):
            self.tick()
        expected = (
            self.plan[self.plan.sleeve.isin(["momentum", "SPY"])]
            .groupby("symbol")
            .cents.sum()
        )
        self.assertEqual(self.api.qty, (expected / 10000).to_dict())
        self.assertEqual(self.api.cash, 60000)
        self.r["risk"]["factor"]["drawdown_p05"] = -0.1
        with self.assertRaises(ValueError):
            self.tick()

    def test_unknown(self):
        self.tick()
        orig = self.api.call

        def fail(path, body=None):
            if body:
                raise TimeoutError()
            return orig(path, body)

        self.api.call = fail
        with self.assertRaises(TimeoutError):
            self.tick()
        with self.assertRaises(RuntimeError):
            self.tick()

    def test_alert(self):
        self.r["alerts"] = ["risk"]
        with self.assertRaises(ValueError):
            self.tick()
        self.assertFalse(self.api.orders)

    def test_quote(self):
        with self.assertRaises(ValueError):
            parse_quotes(
                ["X"],
                {"X": dict(bp=99, ap=100, t="2020-01-01")},
                pd.Timestamp("2026-01-01"),
            )

    def test_sec(self):
        tags = {}
        for name, val in [
            ("Assets", 200),
            ("StockholdersEquity", 100),
            ("NetIncomeLoss", 20),
            ("EarningsPerShareDiluted", 2),
        ]:
            v = dict(
                form="10-K",
                filed="2026-02-01",
                start="2025-01-01",
                end="2025-12-31",
                accn="first",
                val=val,
            )
            if name in ("Assets", "StockholdersEquity"):
                v.pop("start")
            tags[name] = {
                "units": {
                    "USD/shares" if name.startswith("Earnings") else "USD": [
                        v,
                        dict(v, accn="later", filed="2026-04-01", val=999),
                    ]
                }
            }
        result = extract(
            dict(cik=1, facts={"us-gaap": tags}),
            "A",
            "tech",
            1,
            pd.Period("2026-03"),
            10,
        )
        self.assertEqual(result["accessions"], "first")
        self.assertEqual(result["earnings_yield"], 0.2)

        def again():
            return extract(
                dict(cik=1, facts={"us-gaap": tags}),
                "A",
                "tech",
                1,
                pd.Period("2026-03"),
                10,
            )

        combined = tags.pop("StockholdersEquity")
        tags[
            "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"
        ] = combined
        with self.assertRaisesRegex(ValueError, "parent equity"):
            again()
        base = combined["units"]["USD"][0]
        tags["MinorityInterest"] = {"units": {"USD": [dict(base, val=-5)]}}
        tags["ProfitLoss"] = tags.pop("NetIncomeLoss")
        with self.assertRaisesRegex(ValueError, "NetIncomeLoss"):
            again()
        tags["NetIncomeLossAttributableToNoncontrollingInterest"] = {
            "units": {"USD": [dict(base, start="2025-01-01", val=2)]}
        }
        self.assertAlmostEqual(again()["roe"], 18 / 105)


class AuditTest(unittest.TestCase):
    def test_corruption(self):
        import tempfile
        from pathlib import Path
        from audit_facts import audit

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "filings").mkdir()
            (root / "universe.csv").write_text("symbol,cik,sector\nA,1,Tech\n")
            (root / "facts.csv").write_text("symbol,sha256\nA,abc\n")
            (root / "filings/abc.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Corrupt"):
                audit(root, pd.Period("2026-11"))


class Readiness(unittest.TestCase):
    def test_manifest_change(self):
        import tempfile
        from pathlib import Path
        from operations import manifest

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for f in ["prices", "facts", "plan", "universe", "raw"]:
                (root / (f + ".csv")).write_text("a")
            before = manifest(root)
            (root / "raw.csv").write_text("b")
            self.assertNotEqual(manifest(root), before)
