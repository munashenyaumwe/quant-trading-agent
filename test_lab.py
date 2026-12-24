import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from agent import features
from disclosures import analyze
from execution_lab import evaluate
from lab import factors, portfolio
from simulation import freeze, replay
from strategies import build, forecast
from test_platform import fixture


class Lab(unittest.TestCase):
    def test_feature_clock(self):
        r = np.random.default_rng(42).normal(0, 0.02, (87, 24))
        idx = pd.period_range("2010-01", periods=len(r), freq="M")

        def fit():
            return forecast(features(pd.DataFrame(r, index=idx)), r, 74)

        baseline = fit()
        r[74:] = 0.1
        pd.testing.assert_frame_equal(baseline, fit())

    def test_legacy_cohort(self):
        p, f = fixture()
        plan, _, _ = build(p, f, diagnostics=False)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            t = p.index[-2]
            freeze(root, plan, t - 1, t.start_time)
            path = root / "forward" / f"{t}.csv"
            pd.read_csv(path).drop(columns="target_offset").to_csv(path, index=False)
            report = {"risk": {"ml": {}, "factor": {}}}
            replay(root, p, report, True)
            self.assertEqual(report["risk"]["ml"]["months"], 0)
            self.assertEqual(report["risk"]["factor"]["months"], 1)

    def test_buffer(self):
        s = pd.Series(np.arange(40.0, 0, -1))
        sector = pd.Series(np.arange(40) % 8)
        old = pd.Series({22: 0.05, 36: 0.05})
        w = portfolio(s, sector, old, True)
        self.assertIn(22, w)
        self.assertNotIn(36, w)
        self.assertAlmostEqual(w.sum(), 1)
        self.assertLessEqual(w.groupby(sector).sum().max(), 0.25)
        self.assertNotIn(22, portfolio(s, sector, old, False))

    def test_factor_count(self):
        p = pd.DataFrame(np.exp(np.random.default_rng(0).normal(0, 0.05, (25, 22))))
        p["SPY"] = p.pop(21)
        u = pd.DataFrame(
            {
                "sector": np.arange(21) % 6,
                "roe": 0.1,
                "earnings_yield": 0.1,
                "leverage": 1.0,
                "adv20": 1e7,
                "market_cap": 1e9,
            }
        )
        self.assertEqual(factors(p, u)[0].shape, (21, 54))

    def test_disclosure_cutoff(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pd.DataFrame(
                {
                    "cik": "1",
                    "section": "risk",
                    "form": "10-K",
                    "fiscal_quarter": "FY",
                    "symbol": "ABC",
                    "accession": ["a", "b", "c"],
                    "available": ["2022-02-01", "2023-02-01", "2024-02-01"],
                    "text": ["Old.", "New.", "Future."],
                }
            ).to_csv(root / "sections.csv", index=False)
            with patch("platform_cli.research", return_value={}) as call:
                changes = analyze(root, "2024-02")
                call.assert_not_called()
                self.assertEqual(changes.source.iloc[0], "a/b")
                analyze(root, "2024-02", True)
                self.assertEqual(len(call.call_args.kwargs["roles"]), 3)
                self.assertNotIn("Future", str(call.call_args))

    def test_execution(self):
        bars = pd.DataFrame(
            {
                "date": pd.bdate_range("2020-01-01", periods=151),
                "volume": 1e6,
                "vwap": 10,
                "close": 10,
            }
        )
        result = evaluate(bars)
        self.assertEqual(len(result), 9)
        self.assertTrue((result.equal < result.immediate).all())
        with self.assertRaises(ValueError):
            evaluate(bars.iloc[::-1])

    def test_sizing(self):
        from lab import optimize

        sector = pd.Series(np.arange(20) % 4)
        w = pd.Series(0.05, index=sector.index)
        prices = pd.DataFrame(
            np.exp(np.random.default_rng(5).normal(0, 0.05, (25, 20)))
        )
        target = optimize(w, w, prices, sector)
        self.assertAlmostEqual(target.sum(), 1)
        self.assertTrue(target.between(0.019999, 0.080001).all())
        self.assertLessEqual(target.groupby(sector).sum().max(), 0.2500001)
