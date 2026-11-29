"""Behaviour checks on synthetic features; no dataset or model download required."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
import core
from runner import split
from common import protocol


def example(n=4):
    rng=np.random.RandomState(13)
    y=np.repeat(np.arange(n),25)
    centres=np.eye(n,16)
    X=core.nrm(centres[y]+rng.normal(0,.04,(len(y),16))).astype(np.float32)
    T=core.nrm(centres[:,None,:]+rng.normal(0,.02,(n,3,16))).astype(np.float32)
    sup=np.array([i*25 for i in range(n)])
    qry=np.setdiff1d(np.arange(len(y)),sup)
    return X,T,y,sup,qry


class PipelineTests(unittest.TestCase):
    def test_binary_and_multiclass_predictions(self):
        for n in [2,4]:
            X,T,y,sup,qry=example(n)
            out=core.run(X,T,np.zeros(X.shape[1]),sup,y[sup],np.arange(len(y)),qry)
            self.assertEqual(out['final'].shape,(len(qry),))
            self.assertGreater(np.mean(out['final']==y[qry]),.95)
            self.assertEqual(len(out['_diag']['rounds']),3)

    def test_support_labels_do_not_change_stages_one_and_two(self):
        X,T,y,sup,qry=example()
        args=(X,T,np.zeros(X.shape[1]),sup)
        a=core.run(*args,y[sup],np.arange(len(y)),qry)
        b=core.run(*args,(y[sup]+1)%4,np.arange(len(y)),qry)
        for stage in ['zs_raw','zs','induced']:
            np.testing.assert_array_equal(a[stage],b[stage])
        for keep,pred in a['_diag']['rounds']:
            self.assertFalse(keep[sup].any(), 'Support images must not be duplicated as pseudo-labels.')

    def test_no_support_and_no_self_training(self):
        X,T,y,sup,qry=example()
        out=core.run(X,T,np.zeros(X.shape[1]),np.array([],int),np.array([],int),np.arange(len(y)),qry,{'rounds':0})
        np.testing.assert_array_equal(out['post'],out['induced'])
        np.testing.assert_array_equal(out['final'],out['post'])

    def test_inductive_queries_are_disjoint_from_pool(self):
        y=np.repeat(np.arange(4),40)
        sup,pool,qry=split('tulsi',y,3,620,'inductive')
        self.assertEqual(len(set(pool)&set(qry)),0)
        self.assertTrue(set(sup)<=set(pool))
        self.assertEqual(len(sup),12)

    def test_neem_validation_is_balanced_and_excluded(self):
        y=np.repeat(np.arange(4),160)
        sup,qry,val=protocol('neem',y,5,620)
        self.assertEqual(len(val),500)
        np.testing.assert_array_equal(np.bincount(y[val]),np.full(4,125))
        self.assertFalse(set(val)&set(sup))
        self.assertFalse(set(val)&set(qry))
        self.assertFalse(set(sup)&set(qry))
        self.assertEqual(len(sup)+len(qry)+len(val),len(y))


if __name__=='__main__':
    unittest.main()
