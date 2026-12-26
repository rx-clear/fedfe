"""All 32 online subsets, stale private states, re-entry and independent update checks."""
import itertools,unittest
from fedfe.recovery.dropout import round_step, availability, METHODS
from fedfe.baselines.comparison import params
from fedfe.range_check.policy import PROFILES
from fedfe.core.backend import model, np
from fedfe.baselines.fedavg import client_update,average_models
from fedfe.analysis.dropaudit import probability,schedule
from scipy.stats import binom
class OutageTest(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(233)
        data=[]
        self.w=np.array([14,21,37,45,55])
        for n in self.w:
            x=rng.random((n,26))
            y=rng.integers(0,10,size=n)
            data.append((x,y,x[:10],y[:10]))
        h,s=model.initial(data,'Digits',107)
        self.groups={m:params(h,s,np.float64) for m in METHODS}
        self.sites=data
    def test_32_patterns(self):
        start=self.groups
        for pattern in itertools.product((False,True),repeat=5):
            mask=np.asarray(pattern);idx=np.flatnonzero(mask)
            d,j,maxq=round_step(self.sites,start,self.w,mask)
            if len(idx)<4:
                self.assertIs(d,start);self.assertEqual((j,maxq),(0,0));continue
            self.assertNotEqual(j,0)
            weights=self.w[mask]
            for method in ['FedAvg','FedProx']:
                models=[client_update(start[method][i],self.sites[i],3,0,.1,.1 if method=='FedProx' else 0,[i]) for i in idx]
                ref=average_models(models,weights)
                for one in d[method]:
                    for z,v in zip(one,ref):np.testing.assert_allclose(z,v,atol=1e-12)
            h=start['Dynamic5'][0][0]
            changes,candidates=model.local_updates([self.sites[i] for i in idx],h,[start['Dynamic5'][i][1:] for i in idx])
            sc,b=PROFILES[j-1];q=np.rint(changes*sc)
            self.assertLessEqual(abs(q).max(),b);self.assertEqual(maxq,abs(q).max())
            for scale,cap in PROFILES[:j-1]:self.assertGreater(abs(np.rint(changes*scale)).max(),cap)
            ref=h+np.average(q,axis=0,weights=weights).reshape(h.shape)/sc
            reps=average_models(candidates,weights)
            for i in range(5):
                np.testing.assert_allclose(d['Dynamic5'][i][0],ref,atol=1e-12)
                for k in [1,2]:np.testing.assert_allclose(d['FedRep'][i][k],reps[k-1],atol=1e-12)
                if not mask[i]:
                    for m,private in [('Dynamic5',(1,2,3)),('FedRep',(0,3))]:
                        for k in private:self.assertIs(d[m][i][k],start[m][i][k])
    def test_reconnect(self):
        a,_,_=round_step(self.sites,self.groups,self.w,[0,1,1,1,1])
        b,_,_=round_step(self.sites,a,self.w,[1,0,1,0,1])
        self.assertIs(a,b)
        c,_,_=round_step(self.sites,b,self.w,[1,0,1,1,1])
        self.assertFalse(np.array_equal(b['Dynamic5'][0][1],c['Dynamic5'][0][1]))
        self.assertFalse(np.array_equal(b['FedRep'][0][0],c['FedRep'][0][0]))
        self.assertIs(b['FedRep'][1][0],c['FedRep'][1][0])
    def test_thresholds(self):
        for r in [0,5,10,20,30,40,50,100]:
            p=r/100
            self.assertAlmostEqual(probability(p,4),(1-p)**4*(1+4*p))
            for k in range(1,6):
                self.assertAlmostEqual(probability(p,k),binom.sf(k-1,5,1-p))
        tbl=schedule([101],50,[0,10,20,30,40,50])
        self.assertEqual(tbl[tbl.minimum==4].minimum_attempts_for_95pct.tolist(),[50,58,76,111,178,325])
    def test_shared_masks(self):
        self.assertTrue(availability(106,0).all())
        self.assertFalse(availability(106,100).any())
        self.assertTrue((availability(108,10)>=availability(108,30)).all())
        self.assertFalse(np.array_equal(availability(108,30),availability(109,30)))
if __name__=='__main__':unittest.main()
