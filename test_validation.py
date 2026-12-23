import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from dashboard import render
from validation import index_replay


class ValidationTests(unittest.TestCase):
    def setUp(self):
        names = [f"A{i:02}" for i in range(21)]
        self.members = pd.DataFrame(
            {"ticker": names, "start_date": "2010-01-01", "end_date": ""}
        )
        self.prices = pd.DataFrame(
            1.0,
            index=pd.period_range("2020-01", periods=16, freq="M"),
            columns=names + ["SPY"],
        )
        self.months = self.prices.index[-2:]

    def replay(self, exits=None):
        return index_replay(self.prices, self.members, self.months, exits or {})

    def test_future_return_never_changes_selection(self):
        picks = self.replay()[2]
        self.prices.iloc[-1, -2] = 100.0
        pd.testing.assert_frame_equal(picks, self.replay()[2])

    def test_exit_and_unknown_turnover(self):
        self.members.loc[0, "end_date"] = "2021-02-12"
        net, gaps, picks = self.replay()
        self.assertEqual(len(gaps), 3)
        self.assertEqual(net.net.isna().sum(), 6)
        resolved, _, same = self.replay({("2021-03", "A00"): -1.0})
        pd.testing.assert_frame_equal(picks, same)
        self.assertTrue(resolved.net.notna().all())
        self.assertAlmostEqual(resolved.net.iloc[0], 0.95 * 0.999 - 1)

    def test_missing_price(self):
        self.prices.iloc[-1, 0] = float("nan")
        self.assertEqual(len(self.replay()[1]), 3)
        self.prices.iloc[-1, -1] = float("nan")
        with self.assertRaises(ValueError):
            self.replay()

    def test_monitor(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "monitor.json").write_text(json.dumps({"routes": {"ml": "shadow"}}))
            (root / "forward_returns.csv").write_text(
                "entry,sleeve,status,net\n2026-12,ml,missing_prices,\n"
            )
            for equity in [100, 102]:
                render(root, {"health": ["<alert>"], "cash": 50, "equity": equity})
            self.assertEqual(
                list(json.loads((root / "paper_daily.json").read_text()).values()),
                [102],
            )
            page = root / "dashboard.html"
            self.assertIn("&lt;alert&gt;", page.read_text())
            self.assertIn("missing mark", page.read_text())
            self.assertEqual(page.stat().st_mode & 0o077, 0)

    def test_daily_pair(self):
        from repair import verify

        gaps = pd.DataFrame(
            [["2021-04", "A00", "unresolved_ml"]], columns=["month", "symbol", "reason"]
        )

        def fetch(names, start, end, frame):
            return {s: [{"t": end, "v": 1, "c": 1.0}] for s in names}

        self.assertEqual(verify(self.prices, gaps, fetch)[0], {("2021-04", "A00"): 0.0})
        self.prices.at[self.months[-1], "A00"] = 1.5
        self.assertFalse(verify(self.prices, gaps, fetch)[0])
        self.assertFalse(verify(self.prices, gaps, lambda *_: {})[0])

    def test_retry_requires_consistent_adjustment(self):
        from repair import retry

        gaps = pd.DataFrame({"symbol": ["A00"], "reason": ["incomplete_lookback"]})
        self.prices.iloc[0, 0] = float("nan")

        def fetch(*args):
            return {"A00": [{"t": str(m), "v": 1, "c": 1.0} for m in self.prices.index]}

        self.assertEqual(len(retry(self.prices, gaps, fetch)[1]), 1)
        self.prices.iloc[1, 0] = 2
        self.assertTrue(retry(self.prices, gaps, fetch)[1].empty)
