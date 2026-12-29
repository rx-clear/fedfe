"""Offline checks for variable-size medical inputs and invalid-submission sessions."""
from copy import deepcopy
from itertools import product
import unittest

import numpy as np

from experiments.cohort_inputs import partition,SIZES,TASKS,digest
from fedfe.analysis.cohort import verify_inputs,check_record,group
from fedfe.analysis.cost import frame_reference,STAGES
from fedfe.range_check.review import ScaleReview,scale_for


class CohortTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = verify_inputs()

    def test_all_medical_inputs_and_dynamic_scale(self):
        self.assertEqual(set(self.source),set(product(TASKS,SIZES)))
        for (_,n),case in self.source.items():
            rule=ScaleReview(case['reports'],roster_size=n)
            self.assertEqual(rule.scale,case['scale'])
            self.assertEqual(rule.begin('example',rule.scale)[1],tuple(range(1,n+1)))
            self.assertEqual(rule.decide(tuple(range(1,n)),b'ok'),'release')
            self.assertEqual(rule.scale,case['final_scale'])

    def test_fixed_five_default_and_out_of_roster(self):
        self.assertEqual(scale_for([1]*5,[1,2,3,4]),512)
        with self.assertRaises(ValueError):
            ScaleReview([1]*10)
        for reports,size,members in [([1]*5,5,[1,2,3,6]),([1]*10,10,[1,2,3,3]),
                                     ([1]*50,50,[1,2,3]),([1]*10,10,[1,2,3,11]),
                                     ([1]*10,10,[0,2,3,4]),([1]*4,True,[1,2,3,4])]:
            with self.assertRaises(ValueError):
                scale_for(reports,members,roster_size=size)

    def test_retry_for_each_excluded_position(self):
        for n in SIZES:
            for bad in range(1,n+1):
                ranks=[1]*n
                ranks[bad-1]=4
                good=tuple(i for i in range(1,n+1) if i!=bad)
                rule=ScaleReview(ranks,roster_size=n)
                self.assertEqual(rule.begin('test',64)[0],1)
                self.assertEqual(rule.decide(good,b'first'),'retry')
                self.assertEqual(rule.begin('test',512),(2,good,b'first'))
                self.assertEqual(rule.decide(good,b'final'),'release')

    def test_partition_is_reproducible_disjoint_and_complete(self):
        for n in SIZES:
            labels=np.arange(546)%2
            ids=partition(labels,n,101)
            self.assertEqual(ids,partition(labels,n,101))
            self.assertEqual(len(ids),n)
            self.assertGreaterEqual(min(map(len,ids)),4)
            self.assertEqual(sorted(i for a in ids for i in a),list(range(546)))
        with self.assertRaises(ValueError):
            partition(np.arange(5),5,101)

    def fixture(self,n):
        c=self.source['BreastMNIST',n]
        ids=list(range(1,n+1))
        times={k+'_ns':100 for k in STAGES}
        stats=dict(attempt=1,scale=c['scale'],status='release',participants=ids,checked=ids,
                   accepted=ids[:-1],responses=ids[:-1],session='a'*64,sharing_ns=90,guard_ns=2,
                   offline_ns=3,accounting_ns=12,online_ns=sum(times.values()),ct_B=768*n,
                   proof_B=14944*n,sealed_share_B=n*(n-1)*188,**times,
                   **frame_reference(tuple(c['weights'])))
        ref=(np.asarray(c['weights'][:-1])@np.asarray(c['q'][:-1])).tolist()
        return dict(dataset='BreastMNIST',n=n,trial=1,input_digest=digest(c),threshold=3,
                    fault_bound=2,invalid=n,setup_ns=15,registration_ns=10,attempts=[stats],
                    weight_sum=sum(c['weights'][:-1]),key_rows=2,
                    effective_weights=c['weights'][:-1]+[0],reference=ref,decrypted=ref.copy(),
                    commit='b'*64)

    def verify(self,r,seen=None):
        return check_record(r,self.source[r['dataset'],r['n']],1,seen if seen is not None else set())

    def test_bytes_and_valid_control(self):
        rows=[]
        for n in SIZES:
            r=self.verify(self.fixture(n))
            self.assertEqual(r['share_packets'],n*(n-1))
            self.assertEqual(r['directory_digest_down_B'],32*n*n*(n-1))
            self.assertEqual(r['upload_up_B'],16260*n)
            self.assertEqual(r['selected_B'],r['other_B']+r['sealed_both_B']+
                             r['upload_up_B']+r['directory_digest_down_B'])
            rows.append(r)
        self.assertEqual(group(rows)[-1]['directory_digest_down_B'],3920000)

    def test_wrong_aggregate_membership_and_measurement(self):
        base=self.fixture(10)
        for k,v in [('weight_sum',1),('effective_weights',[1]*10),('key_rows',1),
                    ('invalid',2),('reference',[0]*16),('threshold',1),('attempts',[])]:
            with self.subTest(k),self.assertRaises(ValueError):
                self.verify(dict(base,**{k:v}))
        for k,v in [('responses',[1,2,10]),('checked',[1,2,3]),('accepted',[1,2,3,4]),
                    ('deposit_down_B',1),('sharing_ns',1000),('online_ns',1),
                    ('proof_B',0),('status','retry')]:
            row=deepcopy(base)
            row['attempts'][0][k]=v
            with self.subTest(k),self.assertRaises(ValueError):
                self.verify(row)
        # Repeating an incorrect value in the reference column must not suffice.
        r=deepcopy(base)
        r['reference'][3]+=1
        r['decrypted'][3]+=1
        with self.assertRaisesRegex(ValueError,'Decrypted'):
            self.verify(r)

    def test_duplicate_receipt_and_session(self):
        row=self.fixture(20)
        seen=set()
        self.verify(row,seen)
        with self.assertRaisesRegex(ValueError,'receipt'):
            self.verify(row,seen)
        with self.assertRaisesRegex(ValueError,'Session'):
            self.verify(dict(row,commit='c'*64),seen)
