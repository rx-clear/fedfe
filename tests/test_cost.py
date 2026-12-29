"""Cost accounting tests, independent of downloaded images and archived runs."""
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from py_ecc.optimized_bls12_381 import G1, G2

from fedfe.analysis import cost
from fedfe.core.output_data import save
from fedfe.crypto import block_proof as bp
from fedfe.crypto.cost_meter import Meter, elapsed_ns, payload_sizes


class CostTests(unittest.TestCase):
    def test_block_boundaries(self):
        for d,mode in product((1,16,31,32,33,64,65,160),cost.LAYOUTS):
            w = 1 if mode=='coord' else 32
            self.assertEqual(cost.size(mode,d,w),bp.length(mode,d,w))
        self.assertEqual([cost.size(m,16,1 if m=='coord' else 32) for m in cost.LAYOUTS],
                         [19456,18016,14944])
        with self.assertRaises(ValueError):
            cost.size('coord',16,32)

    def test_instrumented_proof(self):
        pub,secret = bp.new_example(1,32,'joint')
        cost_parts = {}
        ct,proof = bp.prove(pub,secret,[-31],timing=cost_parts)
        self.assertTrue(bp.verify(pub,ct,proof))
        self.assertEqual(set(cost_parts),{'bases_ns','cipher_ns','serialize_ns'})
        self.assertTrue(all(x>0 for x in cost_parts.values()))

    def test_exclude_accounting_and_repeated_assertions(self):
        with patch('fedfe.crypto.cost_meter.perf_counter_ns',side_effect=[0,8,10,14,17,23]):
            t = Meter()
            for field in ('upload','guard','recover','accounting','recover'):
                t.mark(field+'_ns')
        self.assertEqual(t.data['recover_ns'],10)
        self.assertEqual(elapsed_ns(t.data),18)

    def test_framed_messages(self):
        for n in (4,5):
            ids = tuple(range(1,n+1))
            weights = (127,128,255,256,65536)[:n]
            sig = bytes(64)
            votes = [((i,weights[i-1],bytes(32)),sig) for i in ids]
            keys = {i:(G1,G1) for i in ids}
            commitments = {i:(G1,)*3 for i in ids}
            manifest = {i:tuple((j,bytes(32)) for j in ids if i!=j) for i in ids}
            stamps = {i:sig for i in ids}
            cache = {(i,j):bytes(188) for i,j in product(ids,ids) if i!=j}
            packages = {i:((None,'up',i,(bytes(768),bytes(14944)),(G2,G2),(0,[0]*7)),sig) for i in ids}
            got = payload_sizes(votes,keys,commitments,manifest,stamps,cache,packages,sig,sig)
            self.assertEqual({k:got[k] for k in cost.FRAMES},cost.frame_reference(weights))
            self.assertEqual(got['upload_up_B'],16260*n)
            self.assertEqual(got['sealed_share_B'],n*(n-1)*188)

    def test_projection_and_missing_history(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for ds in cost.DATASETS:
                (root/ds).mkdir()
                row = dict(dataset=ds,seed=101,step=2,case='reviewed',weights='1 2 3 4 5',
                           reports="1 1 1 1 2",redone=1,extra_uploads=4,provisional=256,final=512,mass=10,
                           included='1 2 3 4',counterfactual_redone='0 1 1 1')
                save(root/ds,'rounds.csv',[row])
            total = cost.projection(root)[-1]
            self.assertEqual(total['extra_uploads'],12)
            self.assertEqual(total['extra_selected_B'],3*sum(cost.frame_reference((1,2,3,4)).values()))
            save(root/ds,'rounds.csv',[dict(row,step=3)])
            with self.assertRaisesRegex(ValueError,'Incomplete'):
                cost.projection(root)
            save(root/ds,'rounds.csv',[dict(row,extra_uploads=3)])
            with self.assertRaisesRegex(ValueError,'Invalid review'):
                cost.projection(root)

    def test_cost_trace_requires_complete_release(self):
        # A synthetic no-change release has exactly one accepted contribution
        # from each of four clients, and one row of timings for all five senders.
        ds = 'VesselMNIST3D'
        data,coords = [],[]
        seed,initial,_,w = cost.PAIRS[ds]
        for idx,arm in enumerate(('original','reviewed')):
            common = dict(dataset=ds,seed=seed,arm=arm,trial=1)
            times = {k+'_ns':1 for k in (*cost.STAGES,'guard','offline','accounting','quantize')}
            times['review_ns'] = idx
            data.append(dict(**common,**times,online_ns=elapsed_ns(times)+1,position=idx+1,
                         attempt=1,clients=5,scale=initial,weights=' '.join(map(str,w)),
                         accepted='1 2 3 4',responders='1 2 3 4',status='release',mass=sum(w[:4]),
                         verified_rows=2,receipt=str(idx)*64,ct_B=3840,proof_B=74720,
                         sealed_share_B=3760,**cost.frame_reference(w)))
            coords.extend(dict(**common,coordinate=j,reference=j,decrypted=j) for j in range(1,17))
        with TemporaryDirectory() as temp, patch.object(cost,'DATASETS',(ds,)), \
                patch.object(cost,'config',return_value={'repeat':1}):
            root = Path(temp)
            save(root,'attempts.csv',data)
            save(root,'coordinates.csv',coords)
            summary,pairs = cost.sessions(root)
            self.assertEqual(len(summary),2)
            self.assertEqual(pairs[0]['delta_selected_B'],0)
            for k,v,msg in (('online_ns',1,'Online timing'),('verified_rows',1,'Release'),
                            ('upload_up_B',0,'Framing'),('responders','1 2 5','Release')):
                with self.subTest(k):
                    save(root,'attempts.csv',[data[0],dict(data[1],**{k:v})])
                    with self.assertRaisesRegex(ValueError,msg):
                        cost.sessions(root)
            save(root,'attempts.csv',data)
            save(root,'coordinates.csv',coords[:-1])
            with self.assertRaisesRegex(ValueError,'Missing coordinate'):
                cost.sessions(root)
