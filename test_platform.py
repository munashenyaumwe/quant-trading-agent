import unittest, sqlite3
from unittest.mock import patch
import numpy as np
import pandas as pd
from strategies import build, snapshots
from execution import deploy, reconcile, check
from platform_cli import research


def fixture():
    rng = np.random.default_rng(21)
    names = ["A" + chr(65 + i // 26) + chr(65 + i % 26) for i in range(45)]
    p = pd.DataFrame(
        np.exp(rng.normal(0, 0.05, (90, 46)).cumsum(axis=0)),
        columns=names + ["SPY"],
        index=pd.period_range(end="2026-11", periods=90, freq="M"),
    )
    f = pd.DataFrame(
        dict(
            symbol=names,
            available="2026-10-15",
            sector=np.arange(45) % 7,
            roe=rng.random(45),
            earnings_yield=rng.random(45),
            leverage=rng.random(45),
        )
    )
    return p, f


class Broker:
    def __init__(self):
        self.orders = {}
        self.scale = 1

    def call(self, path, body=None):
        if path == "clock":
            return dict(is_open=True, timestamp="2026-12-23")
        if path == "account":
            return dict(
                status="ACTIVE",
                cash=100000,
                trading_blocked=False,
                account_blocked=False,
            )
        if path.startswith("assets/"):
            return dict(status="active", tradable=True, fractionable=True)
        if path == "positions":
            return [
                dict(
                    symbol=o["symbol"],
                    qty=o["filled_qty"] * self.scale,
                    current_price=101,
                )
                for o in self.orders.values()
            ]
        if path == "orders?status=open":
            return []
        if path.startswith("orders:"):
            return self.orders.get(path.split("=")[1])
        if path != "orders":
            raise AssertionError(path)
        o = dict(
            **body,
            status="filled",
            filled_qty=float(body["notional"]) / 100,
            filled_avg_price=100,
        )
        self.orders[o["client_order_id"]] = o
        return o


class Platform(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p, cls.f = fixture()
        cls.plan, cls.scores, cls.report = build(cls.p, cls.f)

    def setUp(self):
        self.b = Broker()
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)

    def send(self):
        deploy(self.plan, "2026-11", self.b, self.db)

    def test_flow(self):
        self.send()
        d = reconcile(self.b, self.db)
        self.assertEqual(len(d), 81)
        np.testing.assert_allclose(d.groupby("sleeve").cost.sum(), 20000)
        self.assertAlmostEqual(d.pnl.sum(), 1000)
        with self.assertRaises(ValueError):
            self.send()
        self.b.scale = 2
        with self.assertRaises(ValueError):
            reconcile(self.b, self.db)

    def test_partial(self):
        self.send()
        o = next(iter(self.b.orders.values()))
        o.update(status="partially_filled", filled_qty=o["filled_qty"] / 2)
        self.assertIn("partially_filled", reconcile(self.b, self.db).state.values)

    def test_leak(self):
        prices = self.p.copy()
        prices.iloc[-1] *= 3
        future = self.f.assign(available="2026-12-01", roe=12)
        plan, scores, _ = build(prices, pd.concat([future, self.f]))
        pd.testing.assert_frame_equal(self.scores, scores)
        with self.assertRaises(ValueError):
            snapshots(future, self.f.symbol, self.p.index[-1])

    def test_limits(self):
        with self.assertRaises(ValueError):
            check(self.plan.assign(cents=1))
        with self.assertRaises(ValueError):
            deploy(self.plan, "2025-11", self.b, self.db)

    def test_timeout(self):
        call = self.b.call

        def fail(path, body=None):
            if body:
                raise TimeoutError()
            return call(path, body)

        self.b.call = fail
        with self.assertRaises(TimeoutError):
            self.send()
        with self.assertRaises(sqlite3.IntegrityError):
            self.send()

    @patch("platform_cli.requests.post")
    @patch.dict("os.environ", OPENAI_API_KEY="test", RESEARCH_MODEL="mock")
    def test_research(self, post):
        post.return_value.json.return_value = {
            "output": [{"content": [{"type": "output_text", "text": "test"}]}]
        }
        notes = pd.DataFrame(
            dict(
                symbol=["A", "A"],
                source=["one", "two"],
                available=["2026-10-01", "2026-12-01"],
                excerpt=["good", "future"],
            )
        )
        self.assertEqual(len(research(notes, "2026-11")), 2)
        self.assertNotIn("future", post.call_args.kwargs["json"]["input"])


class DataTest(unittest.TestCase):
    @patch.dict("os.environ", APCA_PAPER_KEY="test", APCA_PAPER_SECRET="test")
    def test_pagination(self):
        from market_data import download
        from unittest.mock import Mock

        symbols = list(fixture()[0].columns[:25])
        dates = pd.period_range(end="2026-11", periods=120, freq="M")

        def fetch(url, params, **kwargs):
            second = "page_token" in params
            result = Mock()
            result.json.return_value = dict(
                next_page_token=None if second else "two",
                bars={
                    s: [
                        dict(t=str(m), c=10)
                        for m in (dates[66:] if second else dates[:66])
                    ]
                    for s in symbols
                },
            )
            return result

        self.assertEqual(download(symbols, dates[-1], fetch).shape, (120, 25))
