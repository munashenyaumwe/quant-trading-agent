import gzip
import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from events import settle
from narratives import collect
from prospective import study
from signals import annual, revisions


def fixture():
    data = {}
    for tag, val in zip(
        [
            "Assets",
            "NetIncomeLoss",
            "NetCashProvidedByUsedInOperatingActivities",
            "PaymentsToAcquirePropertyPlantAndEquipment",
        ],
        [100, 8, 12, 4],
    ):
        rows = []
        for y in [2024, 2025]:
            row = {
                "end": f"{y}-12-31",
                "form": "10-K",
                "filed": f"{y + 1}-02-01",
                "val": val,
            }
            if tag != "Assets":
                row["start"] = f"{y}-01-01"
            rows.append(row)
        data[tag] = {"units": {"USD": rows}}
    return {"cik": 1, "facts": {"us-gaap": data}}


class Research(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)

    def test_time(self):
        self.assertFalse(annual(fixture(), "2026-02-01"))
        self.assertEqual(annual(fixture(), "2026-02-02")["fcf_assets"], 0.08)

    def test_estimates(self):
        cutoff = pd.Timestamp("2026-06-01", tz="UTC")
        f = pd.DataFrame(
            {
                "symbol": "A",
                "eps": [1, 2, 99],
                "period": cutoff,
                "asof": [cutoff - pd.Timedelta(days=d) for d in [31, 1, 0]],
            }
        )
        self.assertEqual(revisions(f, cutoff)["A"], 1)

    def test_events(self):
        f = pd.DataFrame(
            {
                "month": ["2025-07", "2023-05", "2023-06"],
                "symbol": ["JNPR", "FRC", "FRC"],
                "status": "review",
            }
        )
        ex = settle(f, self.root)
        self.assertEqual(list(f.status), ["modeled_event", "review", "no_entry"])
        self.assertEqual(ex, {("2025-07", "JNPR"): 40 / 39.93 - 1})

    def test_edgar(self):
        (self.root / "members.csv").write_text("symbol,cik\nA,1\n")
        filings = [
            {
                "form": "10-K",
                "acceptanceDateTime": f"{y}-02-01T00:00:00Z",
                "reportDate": f"{y - 1}-12-31",
                "accessionNumber": f"0000000001-{y % 100}-000001",
                "primaryDocument": "a.htm",
            }
            for y in [2025, 2026, 2027]
        ]
        doc = "Item 1A. Risk Factors " + "Disclosure. " * 90 + " Item 1B."
        with patch(
            "narratives.get",
            side_effect=[
                json.dumps({"cik": 1, "filings": {"recent": filings}}),
                doc,
                doc,
            ],
        ):
            collect(self.root, "2026-11")
        self.assertTrue((self.root / "lab/edgar/lab/disclosures-2026-11.csv").exists())

    def test_cohort(self):
        raw = json.dumps(fixture()).encode()
        sha = hashlib.sha256(raw).hexdigest()
        (self.root / "filings").mkdir()
        (self.root / "filings" / (sha + ".json.gz")).write_bytes(gzip.compress(raw))
        f = pd.DataFrame(
            [
                {
                    "symbol": f"S{i}",
                    "sector": i % 5,
                    "roe": i,
                    "earnings_yield": i,
                    "cik": 1,
                    "sha256": sha,
                }
                for i in range(25)
            ]
        )
        p = pd.DataFrame(
            1.0,
            index=pd.period_range("2026-12", "2027-02", freq="M"),
            columns=[*f.symbol, "SPY"],
        )
        folder = self.root / "fcf_study"
        study(self.root, p[:1], f, pd.Timestamp("2027-01-25"))
        self.assertFalse(list(folder.glob("*.json")))
        study(self.root, p[:1], f, pd.Timestamp("2027-01-10"))
        study(self.root, p[:1], None, pd.Timestamp("2027-01-11"))
        self.assertTrue(
            study(self.root, p.drop(columns="SPY"), None, pd.Timestamp("2027-03-26"))[
                "missing"
            ]
        )
        self.assertEqual(
            study(self.root, p, None, pd.Timestamp("2027-03-26"))["consecutive"], 1
        )
        self.assertAlmostEqual(
            json.loads((folder / "result-2027-01.json").read_text())["fcf"],
            0.999**2 - 1,
        )
