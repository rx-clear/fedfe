"""Synthetic fixtures for the MedMNIST experiments. No image download required."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments import malicious as trial
from experiments import replay_four
from fedfe.analysis import malicious as audit
from fedfe.core.model import initial
from fedfe.core.output_data import save
from fedfe.range_check.fixed31 import POLICY_ID, encode_round


class ClientSubmissionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(10)
        sites = []
        for nt, nv in zip([98, 99, 110, 119, 120],[14,15,16,16,17]):
            sites.append((rng.random((nt,6)),rng.integers(2,size=nt),
                          rng.random((nv,6)),rng.integers(2,size=nv)))
        self.source = (sites, *initial(sites,'WDBC',11), np.array([len(s[1]) for s in sites]))
        self.ds = 'BreastMNIST'

    def sample(self):
        with patch.object(trial,'init',return_value=self.source):
            return trial.train((self.ds,11,4))

    def test_same_preflight_and_no_clipping(self):
        batch = encode_round(np.array([[0],[10],[-3],[-7],[31]])/512)
        for case in trial.CASES:
            first, bad = trial.submitted(batch,case,1)
            self.assertEqual(bad, ())
            np.testing.assert_array_equal(first.values,batch.values)
        msg, bad = trial.submitted(batch,'overflow_1',2)
        self.assertEqual((msg.scale,msg.limit,msg.values[4,0],bad),(512,31,32,(5,)))
        self.assertFalse(msg.accepted()[4])
        flipped, _ = trial.submitted(batch,'within_flip',2)
        self.assertTrue(flipped.accepted().all())
        self.assertEqual((flipped.values[4,0],batch.values[4,0]),(-31,31))

    def test_one_excluded_two_abort_and_unchecked(self):
        rr, final, _ = self.sample()
        cases = {r['case']:r for r in rr if r['step']==2}
        self.assertEqual(cases['overflow_1']['included_ids'],'1 2 3 4')
        self.assertEqual(cases['overflow_1']['committed_weight'],426)
        self.assertEqual(cases['overflow_2']['accepted_ids'],'1 2 3')
        self.assertEqual(cases['overflow_2']['committed_weight'],0)
        self.assertEqual(cases['overflow_2']['numerator'],'')
        for k in ('unchecked_1','unchecked_2','within_flip','clean'):
            self.assertEqual(cases[k]['committed_weight'],546)
        aborted, = [row for row in final if row['status']!='completed']
        self.assertEqual((aborted['attempts'],aborted['commits'],aborted['accuracy_4_pct']),(2,1,''))

    def test_replay_and_offline_rejection_of_bad_records(self):
        rr, final, sites = self.sample()
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            cfg = dict(datasets=[self.ds],seeds=[11],rounds=4,range_policy=POLICY_ID,clients=5,
                       target=5,minimum=4,attack_start=2,overflow_value=32,direction_verification=False,
                       alpha=.5,split='non_iid',evaluation='validation',client_clipping=False,
                       cases=trial.CASES,input_sha256={self.ds:trial.md.SETS[self.ds][2]})
            (root/'config.json').write_text(json.dumps(cfg))
            (root/'FINISHED.txt').touch()
            dst = root/self.ds
            dst.mkdir()
            for name, data in [('runs',final),('rounds',rr),('sites',sites)]:
                save(dst,name+'.csv',data)
            self.assertEqual(audit.audit(root)['commits'],21)
            with patch.object(replay_four,'init',return_value=self.source):
                self.assertEqual(replay_four.replay(root)[0]['matched_coordinates'],48)
                bad = next(x for x in rr if x['case']=='overflow_1' and x['step']==3)
                orig = bad['numerator']
                bad['numerator'] = ' '.join(['99']*16)
                save(dst,'rounds.csv',rr)
                with self.assertRaises(ValueError):
                    replay_four.replay(root)
                bad['numerator'] = orig
            for field, wrong in [('committed_weight',546),('accepted_ids','1 2 3 4 5'),
                                 ('rejected_ids',''),('max_integer_error',1),('peak_submitted',31)]:
                orig = bad[field]
                bad[field] = wrong
                save(dst,'rounds.csv',rr)
                with self.assertRaises(ValueError):
                    audit.audit(root)
                bad[field] = orig

    def test_no_post_rejection_response_or_duplicate_upload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'config.json').write_text(json.dumps(dict(
                datasets=[self.ds],seed=11,cases=[2],direction_verification=False,
                range_policy=POLICY_ID,plaintext_warmup=1)))
            (root/'FINISHED.txt').touch()
            row = dict(dataset=self.ds, seed=11, invalid_ids='4 5', checked='1 2 3 4 5', uploads='1 2 3 4 5',
                       accepted='1 2 3',sample_weights='98 99 110 119 120',weight_sum=0,scale=512,limit=31,
                       model_step=2,session_round=1,committed=0,responders='',key_rows_verified=0,digest='',
                       equal_coordinates=0,max_abs_error='')
            linked = {(self.ds,11,'overflow_2'):(tuple(self.source[3]),
                      dict(committed_weight='0',scale='512',committed='0'))}
            save(root,'sessions.csv',[row])
            self.assertEqual(audit.secure(root,linked)['secure_aborts'],1)
            for change in [dict(responders='1 2 3'), dict(uploads='1 2 3 4 5 5'), dict(committed=1)]:
                save(root,'sessions.csv',[dict(row,**change)])
                with self.assertRaises(ValueError):
                    audit.secure(root,linked)
