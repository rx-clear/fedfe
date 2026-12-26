"""Check the 10-way local update against the upstream equations, without downloading images."""
import unittest
from fedfe.core.backend import model,np
from fedfe.datasets import vision
from fedfe.range_check.policy import encode,first_fit,select,PROFILES

class ModelTests(unittest.TestCase):
    def test_ten_way_update(self):
        for p in [784,3072]:
            rng=np.random.default_rng(20261225+p)
            data=[]
            for i in range(5):
                x=rng.random((52+i,p),dtype=np.float32)
                y=np.arange(len(x))%10
                data.append((x,y,x,y))
            h,states=model.initial(data,'Digits',101)
            baseline,refstates=model.local_updates(data,h,states)
            converted=[tuple(x.astype(np.float32) for x in private) for private in states]
            test,result=vision.update10(data,h,converted)
            self.assertEqual(test.shape,(5,160))
            np.testing.assert_allclose(test,baseline,atol=1e-6,rtol=1e-5)
            for s,q in zip(refstates,result):
                for u,v in zip(s,q):np.testing.assert_allclose(u,v,atol=1e-6,rtol=1e-5)
            self.assertTrue((abs(test)<=.450001).all())
            reports=[first_fit(x) for x in test]
            for target in (4,5):
                scale,bound=PROFILES[select(reports,target)-1]
                included=(np.abs(encode(test,scale)).max(axis=1)<=bound)
                self.assertGreaterEqual(int(included.sum()),target)

    def test_real_no_clip_path(self):
        y=encode(np.array([[-.45,.45]]),512)
        np.testing.assert_array_equal(y,[[-230,230]])
        self.assertEqual(first_fit(np.array([-.45,.45])),6)
        self.assertEqual(select([1,2,3,4,5],5),5)
        self.assertEqual(select([1,2,3,4,5],4),4)

    def test_multiclass_metrics(self):
        x=np.eye(10,16,dtype=np.float32)
        data=[(x,np.arange(10),x,np.arange(10))]*5
        private=[(np.eye(16),np.zeros(16),np.zeros(10))]*5
        scores,ca,cf,m=vision.evaluate10(data,np.eye(16,10),private)
        np.testing.assert_array_equal(m,np.eye(10)*5)
        self.assertEqual([scores['accuracy'],scores['macro_f1'],ca,cf],[1,1,100,100])
if __name__=='__main__':unittest.main()
