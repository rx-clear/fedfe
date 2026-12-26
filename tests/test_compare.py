"""Independent tests for the fused updates and the two evaluation protocols."""
import unittest
from fedfe.core.backend import np, model
from fedfe.baselines.comparison import steps, params, aggregate, metrics, METHODS, ALT, JOINT
from fedfe.baselines.fedavg import client_update,average_models
from scipy.sparse import csr_matrix

class ComparisonTests(unittest.TestCase):
    def case(self,nc,dim,dtype,sparse=False):
        rng=np.random.default_rng(201+nc)
        n=51
        x=rng.random((n,dim)).astype(dtype)
        if sparse:x=csr_matrix(x*(x<.05))
        y=rng.integers(0,nc,size=n)
        data=(x,y,x,y)
        h,s=model.initial([data]*5,'WDBC' if nc==2 else 'Digits',104)
        p=params(h,s,dtype)[0]
        starts={m:tuple((q+rng.normal(0,.002,size=q.shape)).astype(dtype) for q in p) for m in METHODS}
        before={m:tuple(q.copy() for q in g) for m,g in starts.items()}
        new=steps(x,y,starts)
        for m in METHODS:
            if m in JOINT:
                expected=client_update(starts[m],data,3,0,.1,.1 if m=='FedProx' else 0.,[123])
            else:
                head,*other=starts[m]
                d,c=model.site_step(data,head,other)
                expected=(head+d.reshape(head.shape),*c)
            for a,b in zip(new[m],expected):
                np.testing.assert_allclose(a,b,atol=1e-6 if dtype==np.float32 else 3e-15,rtol=2e-5 if dtype==np.float32 else 3e-13)
            for a,b in zip(starts[m],before[m]):np.testing.assert_array_equal(a,b)
        const=steps(x,y,dict.fromkeys(METHODS,p),mu=0)
        for a,b in zip(const['FedAvg'],const['FedProx']):np.testing.assert_allclose(a,b,atol=1e-6)
    def test_joint_and_block_steps_digits(self):self.case(10,784,np.float32)
    def test_joint_and_block_steps_rgb(self):self.case(10,3072,np.float32)
    def test_joint_and_block_steps_binary(self):self.case(2,784,np.float64)
    def test_sparse_binary(self):self.case(2,300,np.float64,True)
    def test_sharing(self):
        rng=np.random.default_rng(101);w=np.arange(1,6)
        original=[tuple(rng.normal(size=sz) for sz in [(16,10),(784,16),(16,),(10,)]) for _ in range(5)]
        means=average_models(original,w)
        shared={'FedRep':(1,2),'Local':(),'FloatHead':(0,)}
        for m in METHODS:
            g=aggregate(original,w,m)
            for i,p in enumerate(g):
                for k,a in enumerate(p):
                    np.testing.assert_allclose(a,means[k] if k in shared.get(m,(0,1,2,3)) else original[i][k])
    def test_scoring_and_client_gap(self):
        x=np.zeros((2,2));a=np.eye(2,16);h=np.zeros((16,10));b=np.zeros(16)
        sites=[(x,np.array([i,i]),x,np.array([i,i])) for i in range(5)]
        models=[(h,a,b,np.eye(10)[i]) for i in range(5)]
        m,_,_=metrics(sites,models)
        self.assertEqual(m['accuracy_pct'],100)
        self.assertAlmostEqual(m['common_accuracy_pct'],20)
        full=metrics(sites,[models[0]]*5,True)[0]
        self.assertAlmostEqual(full['accuracy_pct'],full['common_accuracy_pct'])
if __name__=='__main__':unittest.main()
