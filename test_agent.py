import unittest
import numpy as np
import pandas as pd
from agent import run,features,weights

def demo():
    return pd.DataFrame(np.random.default_rng(42).normal(.005,.06,(150,40)),
        index=pd.period_range('2000-01',periods=150,freq='M'),
        columns=[f'Fake{i}' for i in range(40)])

class TestAgent(unittest.TestCase):
    def test_future(self):
        r=demo()
        before=weights(features(r),r.values,85)[1]
        r.iloc[85:,0]=.8
        np.testing.assert_allclose(before,weights(features(r),r.values,85)[1])
    def test_costs(self):
        r=demo()
        self.assertTrue((run(r,10)[0].net<=run(r,0)[0].net).all())
    def test_invalid(self):
        r=demo()
        with self.assertRaises(ValueError):
            run(r.drop(r.index[30]))
        r.iloc[50,1]=np.nan
        with self.assertRaises(ValueError):
            run(r)
    def test_weights(self):
        log,p=run(demo())
        self.assertEqual((p.target==.05).sum(),20)
        self.assertAlmostEqual(p.target.sum(),1)
        self.assertAlmostEqual(p.change.sum(),0)
    def test_constant(self):
        r=demo()
        r.iloc[:,:]=.01
        np.testing.assert_allclose(run(r,0)[0].net,.01)

if __name__=='__main__':
    demo().to_csv('demo.csv',index_label='month')
