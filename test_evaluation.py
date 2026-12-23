import unittest

import numpy as np
import pandas as pd

from evaluation import cash_step, challengers, inference
from history_screen import screen
from strategies import build
from test_platform import fixture


class Evaluation(unittest.TestCase):
    def test_cash(self):
        w = pd.Series({"A": 0.5})
        ret, drift = cash_step(w, w * 3, pd.Series(dtype=float))
        self.assertAlmostEqual(ret, 1.25 * 0.9995 - 1)
        self.assertAlmostEqual(drift.A, 0.6)

    def test_tests(self):
        rng = np.random.default_rng(123)
        spy = rng.normal(0.01, 0.04, 100)
        noise = rng.normal(0, 0.01, 100)
        table = inference(
            pd.DataFrame({"SPY": spy, "flat": spy, "alpha": spy + noise + 0.03})
        )
        self.assertTrue((table.holm_p >= table.p).all())
        self.assertTrue((table[table.strategy == "flat"].holm_p == 1).all())
        self.assertTrue((table[table.strategy == "alpha"].holm_p < 0.05).all())

    def test_regime(self):
        p, f = fixture()
        plan, _, _ = build(p, f, diagnostics=False)
        sector = f.set_index("symbol").sector
        p.iloc[-2, p.columns.get_loc("SPY")] = 0.001
        a, info = challengers(p, sector, plan)
        self.assertEqual(info["regime"], "defensive")
        self.assertLessEqual(a[a.sleeve == "adaptive"].cents.sum(), 1000000)
        p.iloc[-1] *= 100
        b, _ = challengers(p, sector, plan)
        pd.testing.assert_frame_equal(a, b)

    def test_dated_screen(self):
        rows = [
            {"t": str(d.date()), "c": 10, "v": 1e6, "vw": 11}
            for d in pd.bdate_range(end="2023-03-31", periods=20)
        ]
        v = {
            "form": "10-K",
            "filed": "2023-03-10",
            "end": "2023-02-01",
            "val": 4e7,
            "accn": "old",
        }
        payload = {
            "facts": {
                "dei": {
                    "EntityCommonStockSharesOutstanding": {
                        "units": {"shares": [v, dict(v, filed="2023-05-01", val=1)]}
                    }
                }
            }
        }
        t = pd.Period("2023-04")
        data = screen(t, rows, rows, payload)
        self.assertEqual(data["market_cap"], 4e8)
        self.assertEqual(data["adv20"], 11e6)
        self.assertEqual(data["basis"], "activity_proxy")
        self.assertEqual(screen(t, rows, rows, payload, 0)["tradable"], 0)
        self.assertEqual(screen(t, rows[1:], rows, payload)["tradable"], 0)
