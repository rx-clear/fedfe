"""Short functional regressions, not security proofs. No dataset required."""
import unittest
from itertools import combinations
from unittest.mock import patch

import pf_g1 as m
from fedfe.range_check.review import ScaleReview


class LabTest(unittest.TestCase):
    def setUp(self):
        self.signers = m.identities()
        self.data = dict(q=[[x] for x in (-31,0,31,-4,5)], w=[1,2,3,4,5], model_hash="a"*64, round=1, scale=128)
        self.enterContext(m.pairing_guard())

    def test_all_responder_sets(self):
        seen = set()
        for n in range(6):
            for live in combinations(m.USERS, n):
                z,s = m.run(self.data, self.signers, live=live)
                self.assertEqual(z, (71,) if n>=3 else None)
                self.assertEqual(s["sent"], n if n>=3 else 0)
                self.assertEqual(s["mass"], 15)
                seen.add(s["session"])
        self.assertEqual(len(seen), 32)

    def test_signed_proof_error_every_client(self):
        for i in m.USERS:
            z,s = m.run(self.data, self.signers, invalid=(i,))
            self.assertEqual(z,(71-i*self.data["q"][i-1][0],))
            self.assertEqual(s["mass"],15-i)
            self.assertEqual(s["valid"],4)
        self.assertEqual(m.run(self.data,self.signers,invalid=(3,4))[1]["sent"],0)

    def test_endpoints_and_rejections(self):
        for x in (-31, 31, 0):
            z,_ = m.run(dict(self.data,q=[[x]]*5),self.signers,live=(1,3,5))
            self.assertEqual(z,(x*15,))
        for x in (-32, 32, False, 2.5):
            with self.assertRaises(ValueError):
                m.run(dict(self.data,q=[[x]]*5),self.signers)
        for w in ([0,1,1,1,1], [True]*5, [2**30]*5):
            with self.assertRaises(ValueError):
                m.run(dict(self.data,w=w),self.signers)
        with self.assertRaises(ValueError):
            m.run(self.data,self.signers,live=(1,1,2))

    def test_key_check_before_decode(self):
        with patch.object(m.p, "make_table", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "aggregate key mismatch"):
                m.run(self.data, self.signers, corrupt_key=True)

    def test_each_row_and_share_encoding(self):
        A = tuple(tuple(m.g.base("test",i,j) for i in range(2)) for j in range(2))
        K = m.commit(A, (9, 7))
        for i in (0,1):
            changed = list(K)
            changed[i] = changed[i]+m.g.generator
            with self.assertRaisesRegex(ValueError,"aggregate key mismatch"):
                m.check_key(A, tuple(changed), (9, 7))
        for bad in (b"",bytes(63),bytes(65),b"\xff"*64):
            with self.assertRaises(ValueError):
                m.unpack(bad)

    def test_share_reply_repair(self):
        z,s = m.run(self.data,self.signers,bad_share=(5,))
        self.assertEqual((z,s["mass"]),((46,),10))
        for live, status in [((1,2,3), "response_stop"), ((1,2,3,4), "ok")]:
            z,s = m.run(self.data,self.signers,live=live,bad_response=(3,))
            self.assertEqual((s["outcome"],s["valid"]),(status,len(live)-1))
        z,s = m.run(self.data,self.signers,live=(1,2,3),delay=True,bad_delayed=True)
        self.assertEqual((z,s["outcome"],s["sent"]),(None,"repair_stop",0))

    def test_one_time_gate(self):
        gate = m.LocalGate(b"a")
        with self.assertRaises(ValueError):
            gate.take(b"b")
        gate.take(b"a")
        with self.assertRaises(ValueError):
            gate.take(b"a")

    def test_review_no_early_release(self):
        review = ScaleReview((1,1,1,1,2))
        z, s = m.run(dict(self.data,scale=256), self.signers, invalid=(5,), review=review)
        self.assertEqual((z,s["sent"],review.state),(None,0,"retry"))
        with self.assertRaises(ValueError):
            m.run(dict(self.data,scale=512,round=2), self.signers, review=review)
        z, s = m.run(dict(self.data,scale=512), self.signers, invalid=(4,), review=review)
        self.assertEqual((z,s["sent"],review.state),(None,0,"abort"))
        with self.assertRaises(ValueError):
            m.run(dict(self.data,scale=512), self.signers, review=review)

    def test_guard(self):
        with self.assertRaisesRegex(AssertionError, "Pairing path reached"):
            m.p.pairing(None,None)


if __name__ == "__main__":
    unittest.main()
