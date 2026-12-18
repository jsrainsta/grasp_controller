import unittest
import numpy as np
from height33 import combine,estimate

class PairTest(unittest.TestCase):
    def test_same_box(self):
        a=dict(top=[1,0,0],cost=.4,level=-45.)
        self.assertEqual(estimate({'a':a,'b':dict(a,level=-75.)},'a'),(-45.,None))
    def test_inputs(self):
        a=dict(top=[205,42,0],cost=.4,level=-45.)
        b=dict(top=[205,-42,0],cost=.7,level=-47.)
        self.assertEqual(estimate({'a':a,'b':b},'a',np.zeros(6))[0],-46.)
        self.assertEqual(estimate({'a':a,'b':dict(b,cost=2.)},'a')[0],-45.)
    def test_select(self):
        old=dict(boxes=[[10,0,40,80],[80,0,130,90]],scores=[.95,.11])
        new=dict(old,scores=[.96,.7])
        self.assertEqual(len(combine(old,new,['a','b'])),2)
        self.assertEqual(len(combine(old,dict(new,boxes=[old['boxes'][0]]*2),['a','b'])),1)
        self.assertEqual(len(combine(dict(old,scores=[.95,.001]),new,['a','b'])),1)
if __name__=='__main__':unittest.main()
