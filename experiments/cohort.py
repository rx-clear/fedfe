"""Run end-to-end checks for a changing number of participants."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from importlib.metadata import version
from itertools import product
import json
from pathlib import Path
import platform
import subprocess
import sys

from experiments.cohort_inputs import TASKS,SIZES,INPUTS
from experiments.dim_inputs import sha_file
from experiments.dimension import cpu_model
from fedfe.paths import ROOT
from fedfe.sources import prepare,CRYPTO


def hashes():
    files = [INPUTS,ROOT/'experiments/cohort_worker.py',ROOT/'fedfe/range_check/review.py',
             ROOT/'fedfe/crypto/cost_meter.py',ROOT/'fedfe/crypto/protocol.py',
             ROOT/'fedfe/crypto/verification.py',ROOT/'fedfe/crypto/block_proof.py']
    return {p.relative_to(ROOT).as_posix():sha_file(p) for p in files}


def measure(ds,n,trial):
    proc = subprocess.run([sys.executable,'-m','experiments.cohort_worker',ds,str(n),str(trial)],
                          capture_output=True,text=True,cwd=ROOT)
    if proc.returncode:
        raise RuntimeError(f'{ds} {n}: '+proc.stderr[-1800:])
    return json.loads(proc.stdout)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--datasets',nargs='+',choices=TASKS,default=list(TASKS))
    ap.add_argument('--sizes',nargs='+',type=int,choices=SIZES,default=list(SIZES))
    ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--repeat',type=int,default=1)
    ap.add_argument('--resume',action='store_true')
    a = ap.parse_args()
    if not 1<=a.workers<=16 or not 1<=a.repeat<=100 or any(len(set(x))!=len(x) for x in [a.datasets,a.sizes]):
        ap.error('Use distinct datasets and sizes, 1-16 workers and 1-100 repetitions')
    prepare(CRYPTO)
    cfg = dict(version=1,datasets=a.datasets,sizes=a.sizes,workers=a.workers,repeat=a.repeat,
               system=platform.system(),cpu=cpu_model(),machine=platform.machine(),
               python=platform.python_version(),py_ecc=version('py-ecc'),hashes=hashes())
    samples = a.out/'samples'
    meta = a.out/'config.json'
    if a.resume:
        if json.loads(meta.read_text(encoding='utf8'))!=cfg:
            raise ValueError('Configuration changed. Use a new output directory.')
    else:
        a.out.mkdir(parents=True,exist_ok=False)
        samples.mkdir()
        meta.write_text(json.dumps(cfg,indent=2)+'\n',encoding='utf8')
    jobs = [(ds,n,t) for t,n,ds in product(range(1,a.repeat+1),a.sizes,a.datasets)]
    def dest(job):
        ds,n,trial = job
        return samples/f'{ds}_{n:02}_{trial:03}.json'
    if a.resume:
        # Check completed entries before continuing an interrupted job.
        from fedfe.analysis.cohort import verify_inputs,check_record
        inputs = verify_inputs()
        seen = set()
        files = set(samples.glob('*.json'))
        for job in jobs:
            target = dest(job)
            if target not in files:
                continue
            files.remove(target)
            check_record(json.loads(target.read_text(encoding='utf8')),inputs[job[:2]],job[2],seen)
        if files:
            raise ValueError('Unexpected session files')
    todo = [j for j in jobs if not dest(j).exists()]
    if todo:
        (a.out/'FINISHED.txt').unlink(missing_ok=True)
    print(len(jobs),'sessions,',len(todo),'remaining, workers',a.workers,flush=True)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        work = {pool.submit(measure,*j):j for j in todo}
        try:
            for idx,f in enumerate(as_completed(work),len(jobs)-len(todo)+1):
                row = f.result()
                path = dest(work[f])
                tmp = path.with_suffix('.tmp')
                tmp.write_text(json.dumps(row,indent=2)+'\n',encoding='utf8')
                tmp.replace(path)
                seconds = sum(x['online_ns'] for x in row['attempts'])/1e9
                print(f'[{idx}/{len(jobs)}]',*work[f],len(row['attempts']),'attempt(s)',round(seconds,3),'s',flush=True)
        except BaseException:
            for f in work:
                f.cancel()
            raise
    (a.out/'FINISHED.txt').write_text('complete\n',encoding='utf8')


if __name__=='__main__':
    main()
