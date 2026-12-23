import unittest, tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from routing import record
from screen import screen
from strategies import build
from test_platform import fixture


class Research(unittest.TestCase):
    def test_forward_only(self):
        p, f = fixture()
        plan, _, report = build(p, f)
        for risk in report["risk"].values():
            risk.update(status="estimated", months=60, drawdown_p05=-0.2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            record(root, plan, p, report, pd.Timestamp("2026-12-23"))
            self.assertEqual(report["cash_reserve_usd"], 40000)
            self.assertTrue(pd.read_csv(root / "shadow_returns.csv").empty)
            p.loc[pd.Period("2026-12")] = 100
            p.loc[pd.Period("2027-01")] = 110
            record(root, plan, p, report, pd.Timestamp("2027-02-03"))
            marks = pd.read_csv(root / "shadow_returns.csv")
            self.assertEqual(set(marks.sleeve), {"ml", "ensemble"})
            np.testing.assert_allclose(marks.pnl_usd, 2000)

    def test_broad(self):
        rng = np.random.default_rng(72)
        names = ["X" + chr(65 + i // 26) + chr(65 + i % 26) for i in range(503)]
        source = pd.DataFrame(
            {"Symbol": names, "CIK": range(503), "GICS Sector": np.arange(503) % 10}
        )
        source.loc[1, "CIK"] = 0

        def bars(symbols, month, **kw):
            kw["exclusions"][names[-1]] = "missing"
            return pd.DataFrame(
                np.exp(rng.normal(0, 0.04, (120, len(symbols))).cumsum(axis=0)),
                columns=symbols,
                index=pd.period_range(end=month, periods=120, freq="M"),
            )

        def facts(*args, **kw):
            return pd.DataFrame(
                dict(
                    symbol=names,
                    available="2026-10-01",
                    sector=np.arange(503) % 10,
                    roe=rng.random(503),
                    earnings_yield=rng.random(503),
                    leverage=rng.random(503),
                )
            )

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("screen.download", bars),
            patch("screen.refresh", facts),
        ):
            result = screen(Path(tmp), pd.Period("2026-11"), source)
            self.assertEqual(result["eligible"], 501)
            self.assertFalse((Path(tmp) / "plan.csv").exists())
