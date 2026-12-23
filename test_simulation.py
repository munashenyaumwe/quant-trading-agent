import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from routing import route
from simulation import freeze, replay, step, stress
from strategies import build
from test_platform import fixture
from walkforward import momentum


class Simulation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p, cls.f = fixture()
        cls.plan, _, cls.report = build(cls.p, cls.f)

    def test_no_selected_history(self):
        modes = route(self.plan, self.report)
        for s in ["momentum", "factor"]:
            self.assertEqual(modes[s], "risk_cash")
            self.assertNotIn("terminal_p05", self.report["risk"][s])
        self.assertEqual(modes["ml"], "shadow")
        self.assertEqual(modes["ensemble"], "quarantine")

    def test_drawdown_and_floor(self):
        self.assertNotIn("terminal_p05", stress(np.zeros(59)))
        r = stress(np.full(60, -0.01))
        self.assertAlmostEqual(r["drawdown_p05"], 0.99**60 - 1)
        self.assertEqual(r["loss_probability"], 1)
        with self.assertRaises(ValueError):
            stress([np.nan] * 60)

    def test_turnover(self):
        w = pd.Series({"A": 0.5, "B": 0.5})
        net, drift = step(w, pd.Series({"A": 2.0, "B": 1.0}), pd.Series(dtype=float))
        self.assertAlmostEqual(net, 0.999 * 1.5 - 1)
        net, _ = step(w, w * 2, drift)
        self.assertAlmostEqual(net, -0.001 / 3)

    def test_no_future_selection(self):
        sectors = self.f.set_index("symbol").sector
        initial = momentum(self.p, sectors)
        p = self.p.copy()
        p.iloc[-1] *= 2
        revised = momentum(p, sectors)
        self.assertEqual(initial.holdings.tolist(), revised.holdings.tolist())
        self.assertNotEqual(initial.net.iloc[-1], revised.net.iloc[-1])
        plan, _, _ = build(self.p.iloc[:-2], self.f.assign(available="2026-08-15"))
        self.assertEqual(
            initial.holdings.iloc[-1].split(),
            plan[plan.sleeve == "momentum"].symbol.tolist(),
        )
        p.loc[p.index[-1], initial.holdings.iloc[-1].split()[0]] = np.nan
        with self.assertRaises(ValueError):
            momentum(p, sectors)

    def test_frozen_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = {"risk": {"factor": {}}}
            prices = self.p.copy()
            for entry in prices.index[-61:-1]:
                freeze(root, self.plan, entry - 1, entry.start_time)
            last = prices.index[-2]
            freeze(root, self.plan.iloc[::-1], last - 1, last.start_time)
            bad = prices.copy()
            bad.loc[
                bad.index[-1], self.plan[self.plan.sleeve == "factor"].symbol.iloc[0]
            ] = np.nan
            replay(root, bad, report, write=True)
            self.assertEqual(report["risk"]["factor"]["months"], 0)
            replay(root, prices, report, True)
            result = report["risk"]["factor"]
            self.assertEqual(result["status"], "estimated")
            replay(root, bad, report)
            self.assertEqual(result, report["risk"]["factor"])
            self.assertEqual(
                result,
                stress(
                    pd.read_csv(
                        root / "forward_returns.csv", float_precision="round_trip"
                    ).net
                ),
            )
