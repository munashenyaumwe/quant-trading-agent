import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from historical import backtest, metrics, outcome, reconstruct
from test_platform import fixture


class History(unittest.TestCase):
    def test_exit(self):
        p, _f = fixture()
        p.iloc[-1, 0] = np.nan
        with self.assertRaises(ValueError):
            outcome(p, p.index[-3], ["AAA"], {})
        self.assertEqual(
            outcome(p, p.index[-3], ["AAA"], {("2026-11", "AAA"): -1}).iloc[0], 0
        )

    def test_intervals(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "members.csv").write_text(
                "symbol,sector,cik,start,end\nAAA,IT,1,2020-01-10,2020-03-10\n"
            )
            (root / "raw.csv").write_text("month,AAA\n2020-01,4\n")
            out = reconstruct(root, pd.period_range("2020-01", periods=4, freq="M"))
            self.assertEqual(out.signal.tolist(), ["2020-02", "2020-03"])
            self.assertEqual(set(out.status), {"missing SEC"})

    def test_risk(self):
        a = pd.Series([-0.5, 1.0])
        stats = metrics(a, a)
        self.assertAlmostEqual(stats["max_drawdown"], -0.5)
        self.assertAlmostEqual(stats["alpha"], 0)
        self.assertAlmostEqual(stats["cagr"], 0)

    def test_future_mutation(self):
        prices, f = fixture()
        t = prices.index[-3]
        f = f.assign(signal=str(t), available="2026-08-15", status="ok")
        a, ic, w = backtest(prices, f, [t], {})
        prices.iloc[-1] *= 2
        b, _, v = backtest(prices, f, [t], {})
        pd.testing.assert_frame_equal(w, v)
        self.assertEqual(len(a), 5)
        self.assertTrue((b.net > a.net).all())
        self.assertEqual(len(ic), 8)

    def test_eligibility(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "members.csv").write_text(
                "symbol,sector,cik,start,end\nAAA,IT,1,2018-01-01,\n"
            )
            (root / "raw.csv").write_text("month,AAA\n2020-01,4\n")
            header = "signal,symbol,asof,close,adv20,market_cap,tradable\n"
            dates = pd.period_range("2020-02", periods=1, freq="M")
            for date in ["2020-01-31", "2020-02-10"]:
                (root / "eligibility.csv").write_text(
                    header + f"2020-02,AAA,{date},4,6000000,400000000,1\n"
                )
                if date == "2020-01-31":
                    self.assertEqual(
                        reconstruct(root, dates).iloc[0].status, "ineligible"
                    )
                else:
                    with self.assertRaises(ValueError):
                        reconstruct(root, dates)
