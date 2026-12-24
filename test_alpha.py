import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from alpha_data import extras, fundamentals, observations, optional
from alpha_edgar import extract_pair, pairs
from alpha_lab import diagnostics, exposures, predict, weights
from alpha_shadow import shadow
from test_phase import fixture


class Alpha(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)

    def test_vintage(self):
        obs = observations(fixture())
        self.assertEqual(fundamentals(obs, "2026-02-02")["fcf_assets"], 0.08)
        self.assertNotIn("income_growth", fundamentals(obs, "2026-02-01"))

    def test_quarters(self):
        dates = pd.period_range("2022Q4", periods=13, freq="Q")
        rows = []
        for i, q in enumerate(dates[:-1]):
            d = str(q.end_time.date())
            rows.append((d, 0, d, "quarter", "income", i * i, ""))
        rows.extend(
            [
                ("2025-10-21", 0, "2025-09-30", "nine", "income", 50, "2025-01-01"),
                ("2026-01-15", 0, "2025-12-31", "year", "income", 194, "2025-01-01"),
            ]
        )
        self.assertAlmostEqual(
            fundamentals(rows, "2026-01-16")["income_surprise"],
            80 / np.std(np.arange(16, 80, 8), ddof=1),
        )
        self.assertNotIn("income_surprise", fundamentals(rows, "2026-01-15"))

    def test_insider_cutoff(self):
        p = self.path / "insiders.csv"
        p.write_text(
            "symbol,event_id,available,transaction,signed_usd\nA,1,2025-01-20,2025-01-15,10\nA,2,2025-02-01,2025-01-15,100\n"
        )
        self.assertEqual(
            extras(optional(self.path), pd.Period("2025-02")).at["A", "insider_net"], 10
        )
        with p.open("a") as f:
            f.write("A,1,2025-01-20,2025-01-15,10\n")
        with self.assertRaises(ValueError):
            optional(self.path)

    def test_edgar_dates(self):
        rows = [
            {
                "form": "10-Q",
                "acceptanceDateTime": f"{y}-05-10T12:00:00Z",
                "reportDate": f"{y}-03-31",
                "accessionNumber": f"0000000001-{str(y)[2:]}-000001",
                "primaryDocument": "a.htm",
            }
            for y in [2023, 2024, 2025]
        ]
        found = list(
            pairs(
                rows,
                pd.Timestamp("2024-01-01", tz="UTC"),
                pd.Timestamp("2025-05-10", tz="UTC"),
            )
        )
        self.assertEqual(len(found), 1)
        doc = "Item 1A. Risk Factors " + "Disclosure. " * 90 + " Item 2."
        with patch("alpha_edgar.get", return_value=doc) as mock:
            for _ in range(2):
                self.assertEqual(len(extract_pair(1, "A", *found[0], self.path)), 1)
            self.assertEqual(mock.call_count, 2)

    def test_neutral(self):
        sector = pd.Series(["a"] * 14 + ["b"] * 25 + ["c"])
        w = weights(pd.Series(np.arange(40)), sector, None, "neutral")
        self.assertEqual(len(w), 20)
        np.testing.assert_allclose(
            w.groupby(sector).sum(), sector.value_counts(normalize=True).sort_index()
        )

    def test_purge(self):
        dates = pd.period_range("2021-01", periods=16, freq="M")
        self.assertEqual(predict(dict.fromkeys(dates), dates[-1], None), ({}, []))

    def test_bias(self):
        d = diagnostics(pd.DataFrame(np.random.default_rng(5).normal(size=(24, 6))))
        self.assertTrue(d.deflated_probability.between(0, 1).all())
        self.assertTrue(d.family_pbo.between(0, 1).all())

    def test_exposure_dates(self):
        dates = pd.period_range("2020-01", periods=24, freq="M")
        f = pd.DataFrame(
            np.random.default_rng(1).normal(size=(24, 7)),
            index=dates + 2,
            columns=["RF", "Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"],
        )
        path = self.path / "factors.csv"
        f.to_csv(path, index_label="month")
        n = pd.DataFrame({"s": (f.RF + 2 * f.HML).values}, index=dates)
        self.assertAlmostEqual(exposures(n, path).at["s", "HML"], 2)

    def test_shadow(self):
        base = self.path / "fcf_study"
        base.mkdir()
        src = base / "cohort-2027-01.json"
        src.write_text(
            json.dumps(
                {
                    "created": "2027-01-01",
                    "entry": "2027-01",
                    "inputs": {
                        str(i): {"sector": i % 5, "earnings_yield": i}
                        for i in range(25)
                    },
                }
            )
        )
        p = pd.DataFrame(
            1.0,
            index=pd.period_range("2026-12", periods=3, freq="M"),
            columns=[*map(str, range(25)), "SPY"],
        )
        shadow(self.path, p[:1], pd.Timestamp("2027-01-02"))
        src.write_text("{}")
        shadow(self.path, p[:1], pd.Timestamp("2027-01-03"))
        shadow(self.path, p.drop(columns="SPY"), pd.Timestamp("2027-03-01"))
        self.assertFalse((self.path / "alpha_shadow/result-2027-01.json").exists())
        shadow(self.path, p, pd.Timestamp("2027-03-02"))
        self.assertAlmostEqual(
            json.loads((self.path / "alpha_shadow/result-2027-01.json").read_text())[
                "value"
            ],
            0.999**2 - 1,
        )
