"""Scale review decisions and their observable consequences. No dataset downloads."""
from contextlib import redirect_stdout
from io import StringIO
from itertools import product
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments import review
from fedfe.analysis import review as audit
from fedfe.core.model import initial
from fedfe.core.output_data import save
from fedfe.range_check.fixed31 import SCALES
from fedfe.range_check.review import ScaleReview


class ReviewTests(unittest.TestCase):
    def test_each_report_and_excluded_position(self):
        count = 0
        for ranks in product(range(1,5),repeat=5):
            for missing in range(1,6):
                members = tuple(i for i in range(1,6) if i != missing)
                rule = ScaleReview(ranks)
                first = SCALES[max(ranks)-1]
                expected = min(SCALES[ranks[i-1]-1] for i in members)
                self.assertEqual(rule.begin('A',first),(1,(1,2,3,4,5),b''))
                action = rule.decide(members,b'ack')
                if first!=expected:
                    self.assertEqual(action,'retry')
                    self.assertEqual(rule.begin('A',expected),(2,members,b'ack'))
                    action = rule.decide(members)
                self.assertEqual((rule.scale,action),(expected,'release'))
                count += 1
        self.assertEqual(count,5120)

    def test_second_failure_never_reopens(self):
        rule = ScaleReview((1,1,1,1,3))
        rule.begin('initial',128)
        self.assertEqual(rule.decide((1,2,3,4)),'retry')
        with self.assertRaises(ValueError):
            rule.begin('other',512)
        rule.begin('initial',512)
        self.assertEqual(rule.decide((1,2,3)),'abort')
        with self.assertRaises(ValueError):
            rule.begin('initial',512)

    def test_one_release_per_coordinator(self):
        rule = ScaleReview((1,1,1,2,2))
        rule.begin('model',256)
        self.assertEqual(rule.decide((1,2,3,4)),'release')
        with self.assertRaises(ValueError):
            rule.decide((1,2,3,4))
        with self.assertRaises(ValueError):
            rule.begin('model',256)

    def test_rejoin_and_duplicates_refused(self):
        for ids in ((1,2,3,5), (1,2,2,4), (4,3,2,1), (1,2,3,4,5)):
            rule = ScaleReview((1,1,1,1,4))
            rule.begin('model',64)
            rule.decide((1,2,3,4))
            rule.begin('model',512)
            with self.assertRaises(ValueError):
                rule.decide(ids)
            self.assertEqual(rule.state,'abort')
        for reports in ((1,1,2,5,5),(1,2,3,4,0),(True,1,1,1,1),(1,1,1,2,6),(1,2,3,4)):
            with self.assertRaises(ValueError):
                ScaleReview(reports)

    def test_reencode_original_floats(self):
        x = np.array([1.1,3,5,7,49])[:,None]/512
        w = np.array([1,2,3,4,5])
        # First round-to-even quantization loses information. Multiplying those
        # integers by two would fail this test.
        tries,z,mass = review.evaluate_attempt(x,w,(1,1,1,1,2),(5,))
        self.assertEqual([row[3] for row in tries],['retry','release'])
        self.assertEqual((int(z[0]),mass),(50,10))
        self.assertNotEqual(int(z[0]),int(w[:4]@np.rint(x[:4,0]*256))*2)
        for bad,again in [((4,5),()), ((5,),(4,))]:
            attempts,z,mass = review.evaluate_attempt(x,w,(1,1,1,1,2),bad,again)
            self.assertEqual((attempts[-1][-1],z,mass),('abort',None,0))

    def test_accepted_coarse_report_is_outside_claim(self):
        x = np.ones((5,1))/512
        attempts,_,_ = review.evaluate_attempt(x,np.arange(1,6),(1,1,1,1,4))
        self.assertEqual((len(attempts),attempts[-1][1]),(1,64))

    def test_small_replay_and_corrupt_rows(self):
        rng = np.random.default_rng(11)
        sites = [(rng.random((n,6)),rng.integers(2,size=n),rng.random((v,6)),rng.integers(2,size=v))
                 for n,v in zip([98,99,110,119,120],[14,15,16,16,17])]
        h,state = initial(sites,'WDBC',11)
        mock = sites,h,state,np.array([98,99,110,119,120])
        ds = 'BreastMNIST'
        with patch.object(review,'init',return_value=mock):
            logs,end = review.train((ds,11,4))
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            (root/ds).mkdir()
            cfg = dict(seeds=[11],datasets=[ds],rounds=4,policy='review-v1',scales=SCALES,
                       limit=31,minimum=4,target=5,attack_start=2,bad_client=5,overflow=32,split='non_iid',
                       alpha=.5,client_clipping=False,evaluation='validation clients 1-4',
                       direction_verification=False,input_sha256={ds:review.md.SETS[ds][2]})
            (root/'config.json').write_text(json.dumps(cfg))
            (root/'FINISHED.txt').touch()
            save(root/ds,'runs.csv',end)
            save(root/ds,'rounds.csv',logs)
            with patch('fedfe.core.backend.init',return_value=mock):
                checked = audit.audit(root,replay=True)
            self.assertEqual((checked['matched_coordinates'],checked['alternate_reports']),(48,12))
            observed = next(r for r in audit.read(root/ds/'rounds.csv') if r['case']=='reviewed' and r['step']=='2')
            for bad in (dict(final='32'),dict(counterfactual_redone=''),dict(mass='546'),
                        dict(extra_uploads='8'),dict(numerator='9 9 9')):
                with self.assertRaises(ValueError):
                    audit.validate_round(dict(observed,**bad))
