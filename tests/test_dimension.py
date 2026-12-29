"""Local regression checks for the public update benchmark."""
import json
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

from experiments import dimension as bench
from experiments.dim_worker import run
from fedfe.analysis import dimension as audit
from fedfe.crypto import block_proof
from fedfe.paths import ROOT


class DimensionTests(TestCase):
    def setUp(self):
        self.cfg = dict(version=1,datasets=['BreastMNIST'],dims=[16],widths=[8],
                        repeat=1,workers=1,system='test',machine='test',cpu='test',
                        python='test',py_ecc='test',vector_sha256=audit.sha_file(audit.VECTORS),
                        block_sha256=audit.sha_file(ROOT/'fedfe/crypto/block_proof.py'),
                        worker_sha256=audit.sha_file(ROOT/'experiments/dim_worker.py'))

    def sample(self,job):
        scale,digest = audit.inputs()[job['dataset'],job['d']]
        n,c,p = audit.lengths(job['d'],job['mode'],job['width'])
        return dict(**job,blocks=n,ct_B=c,proof_B=p,verified=1,scale=scale,input_sha256=digest,
                    generate_ns=5000000,verify_ns=12000000,generate_cpu_ns=4500000,
                    verify_cpu_ns=9000000,warm_hwm_B=4000000,after_generate_hwm_B=4200000,
                    peak_rss_B=4195904)

    def test_grid_has_single_baseline(self):
        jobs = bench.grid(audit.TASKS,audit.DIMS,audit.WIDTHS,1)
        self.assertEqual(len(jobs),135)
        self.assertEqual(sum(j['d'] for j in jobs),13392)
        self.assertEqual(sum(j['mode']=='coord' for j in jobs),15)
        self.assertTrue(all(j['width']==1 for j in jobs if j['mode']=='coord'))
        self.assertEqual(len(audit.inputs()),15)

    def test_width_crosses_block_boundary(self):
        for d in (1,8,9,16,31,32,33,64,65,128,256):
            for w in audit.WIDTHS:
                for m in ('linear','joint'):
                    n,c,p = audit.lengths(d,m,w)
                    self.assertEqual((n,c),((d+w-1)//w,48*d))
                    self.assertEqual(p,block_proof.length(m,d,w))
                    self.assertEqual(p-audit.lengths(d,'joint',w)[2],192*d if m=='linear' else 0)
        self.assertEqual(audit.lengths(256,'joint',32),(8,12288,238336))
        self.assertEqual(audit.lengths(256,'joint',64),(4,12288,237952))

    def test_live_worker(self):
        row = run(dict(values=[-31,31],d=2,client=1,scale=256),'joint',8)
        self.assertEqual((row['verified'],row['blocks'],row['proof_B']),(1,1,1952))
        for k in audit.CLOCKS+audit.RSS:
            self.assertGreater(row[k],0)

    def test_detect_incorrect_fields(self):
        raw = self.sample(bench.grid(['BreastMNIST'],[16],[8],1)[1])
        vectors = audit.inputs()
        for k,v in dict(input_sha256='bad',scale=5,verified=0,ct_B=42,proof_B=1,
                        generate_ns=-1,verify_cpu_ns=0,peak_rss_B=0,blocks=1).items():
            with self.subTest(k),self.assertRaises(ValueError):
                audit.check_sample(dict(raw,**{k:v}),vectors)
        row = audit.check_sample(raw,vectors)
        self.assertEqual(row['observed_peak_B'],4200000)
        self.assertEqual(row['hwm_nonmonotonic'],1)
        self.assertEqual(row['hwm_increment_MiB'],200000/2**20)
        self.assertAlmostEqual(row['elapsed_s'],0.017)
        self.assertAlmostEqual(row['cpu_s'],0.0135)

    def test_complete_subset_audit_and_duplicate_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            samples = root/'samples'
            samples.mkdir()
            (root/'config.json').write_text(json.dumps(self.cfg))
            (root/'FINISHED.txt').write_text('complete\n')
            jobs = bench.grid(['BreastMNIST'],[16],[8],1)
            for job in jobs:
                f = samples/f"{job['index']:05}.json"
                f.write_text(json.dumps(self.sample(job)))
            with patch('builtins.print'):
                report = audit.audit(root,root/'summary')
            self.assertEqual(report['verified'],3)
            html = (root/'summary/report.html').read_text(encoding='utf8')
            self.assertIn('15,040',html)
            self.assertNotIn('https://',html)
            rows = audit.load_run(root,self.cfg)
            contrast = audit.paired(rows)[-1]
            self.assertEqual(contrast['grouping_saved_B'],1344)
            self.assertEqual(contrast['joint_saved_B'],3072)
            self.assertEqual(contrast['saved_B'],4416)
            f.write_text(json.dumps(dict(self.sample(jobs[0]),index=3)))
            with self.assertRaisesRegex(ValueError,'duplicate'):
                audit.load_run(root,self.cfg)
            f.unlink()
            with self.assertRaisesRegex(ValueError,'Missing'):
                audit.load_run(root,self.cfg)

    def test_resume_checks_existing_work(self):
        jobs = bench.grid(['BreastMNIST'],[16],[8],1)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            f = dest/'00001.json'
            f.write_text(json.dumps(self.sample(jobs[0])))
            self.assertEqual(bench.pending(dest,jobs),jobs[1:])
            f.write_text(json.dumps(self.sample(jobs[1])))
            with self.assertRaisesRegex(ValueError,'Mislabeled'):
                bench.pending(dest,jobs)
            f.write_text(json.dumps(dict(self.sample(jobs[0]),verified=0)))
            with self.assertRaisesRegex(ValueError,'Verification'):
                bench.pending(dest,jobs)

    def test_summary_uses_paired_totals(self):
        inputs = audit.inputs()
        rows = []
        for ds,a,b in zip(audit.TASKS,[1,5,7],[8,2,6]):
            for job in bench.grid([ds],[16],[8],1):
                sample = dict(self.sample(job),generate_ns=int(a*1e9),verify_ns=int(b*1e9))
                rows.append(audit.check_sample(sample,inputs))
        r = audit.summary(rows)[0]
        self.assertEqual(r['elapsed_s'],9)
        self.assertEqual(r['min_elapsed_s'],7)
        self.assertEqual(r['max_elapsed_s'],13)

    def test_config_validation(self):
        audit.validate_config(self.cfg)
        for change in [dict(repeat=0),dict(workers=0),dict(dims=[16,16]),dict(worker_sha256='bad'),
                       dict(vector_sha256='bad'),dict(block_sha256='bad'),dict(widths=[1])]:
            with self.assertRaises(ValueError):
                audit.validate_config({**self.cfg,**change})
