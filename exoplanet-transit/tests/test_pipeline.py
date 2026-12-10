import unittest
import numpy as np
from pipeline import phase_fold, preprocess, extract, synthetic
class Tests(unittest.TestCase):
    def test_phase(self):
        np.testing.assert_allclose(phase_fold(np.array([0,2,4]),2,0),[0,0,0])
    def test_invalid_period(self):
        with self.assertRaises(ValueError): phase_fold(np.arange(5),0,0)
    def test_flat(self):
        t,raw,flat=preprocess(np.arange(100)*.02,np.ones(100)); np.testing.assert_allclose(flat,1,atol=1e-10)
    def test_features(self):
        _,_,t,f,p,e,h=next(synthetic()); x,_=extract(t,f,p,e,h); self.assertEqual(len(x),5); self.assertTrue(np.isfinite(x).all())
    def test_missing(self):
        f=np.ones(100); f[5]=np.nan; t,_,_=preprocess(np.arange(100)*.02,f); self.assertEqual(len(t),99)
if __name__=='__main__': unittest.main()
