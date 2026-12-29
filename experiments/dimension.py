"""Sweep model dimensions and proof layouts with a fresh interpreter per observation."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

from experiments.dim_inputs import TASKS,DIMS,WIDTHS,VECTORS,sha_file
from fedfe.paths import ROOT
from fedfe.sources import prepare


def cpu_model():
    if sys.platform=='linux':
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                return line.partition(':')[2].strip()
    return platform.processor() or platform.machine()


def grid(datasets,dims,widths,repeat):
    layouts = [('coord',1)]+[(m,w) for w in widths for m in ('linear','joint')]
    result = []
    for rep in range(1,repeat+1):
        for di,d in enumerate(dims):
            for ti,ds in enumerate(datasets):
                offset = (di+3*ti+rep-1)%len(layouts)
                for mode,width in layouts[offset:]+layouts[:offset]:
                    result.append(dict(index=len(result)+1,trial=rep,dataset=ds,d=d,mode=mode,width=width))
    return result


def measure(job,case):
    request = dict(case=case,mode=job['mode'],width=job['width'])
    proc = subprocess.run([sys.executable,'-m','experiments.dim_worker'],cwd=ROOT,
                          input=json.dumps(request),capture_output=True,text=True)
    if proc.returncode:
        raise RuntimeError(str(job)+'\n'+proc.stderr[-1200:])
    return {**job,**json.loads(proc.stdout)}


def pending(raw,jobs):
    """Validate any existing checkpoint before charging for new measurements."""
    from fedfe.analysis.dimension import inputs,check_sample
    source = inputs()
    missing = []
    files = set(raw.glob('*.json'))
    for job in jobs:
        target = raw/f"{job['index']:05}.json"
        if target not in files:
            missing.append(job)
            continue
        files.remove(target)
        row = json.loads(target.read_text(encoding='utf8'))
        if any(row.get(k)!=v for k,v in job.items()):
            raise ValueError(f'Mislabeled checkpoint {target.name}')
        check_sample(row,source)
    if files:
        raise ValueError('Unexpected checkpoint files')
    return missing


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--datasets',nargs='+',choices=TASKS,default=list(TASKS))
    ap.add_argument('--dims',nargs='+',type=int,choices=DIMS,default=list(DIMS))
    ap.add_argument('--widths',nargs='+',type=int,choices=WIDTHS,default=list(WIDTHS))
    ap.add_argument('--repeat',type=int,default=1)
    ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--resume',action='store_true')
    a = ap.parse_args()
    if not 1<=a.workers<=32 or not 1<=a.repeat<=100 or any(len(set(l))!=len(l) for l in (a.datasets,a.dims,a.widths)):
        ap.error('Use distinct selections, 1-32 workers and 1-100 repetitions')
    prepare(['block_proof'])
    cfg = dict(version=1,datasets=a.datasets,dims=a.dims,widths=a.widths,repeat=a.repeat,workers=a.workers,
               python=platform.python_version(),system=platform.system(),machine=platform.machine(),
               py_ecc=version('py-ecc'),cpu_count=os.cpu_count(),cpu=cpu_model(),vector_sha256=sha_file(VECTORS),
               block_sha256=sha_file(ROOT/'fedfe/crypto/block_proof.py'),
               worker_sha256=sha_file(ROOT/'experiments/dim_worker.py'))
    jobs = grid(a.datasets,a.dims,a.widths,a.repeat)
    data = {(r['dataset'],r['d']):r for r in json.loads(VECTORS.read_text(encoding='utf8'))}
    raw = a.out/'samples'
    manifest = a.out/'config.json'
    if a.resume:
        if json.loads(manifest.read_text(encoding='utf8'))!=cfg:
            raise ValueError('Configuration mismatch on resume')
    else:
        a.out.mkdir(exist_ok=False,parents=True)
        raw.mkdir()
        manifest.write_text(json.dumps(cfg,indent=2)+'\n',encoding='utf8')
    def path(job):
        return raw/f"{job['index']:05}.json"
    todo = pending(raw,jobs)
    if todo:
        (a.out/'FINISHED.txt').unlink(missing_ok=True)
    print('Grid',len(jobs),'remaining',len(todo),'workers',a.workers,flush=True)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        work = {pool.submit(measure,j,data[j['dataset'],j['d']]):j for j in todo}
        try:
            for done,f in enumerate(as_completed(work),len(jobs)-len(todo)+1):
                row = f.result()
                dest = path(work[f])
                tmp = dest.with_suffix('.tmp')
                tmp.write_text(json.dumps(row,indent=2)+'\n',encoding='utf8')
                tmp.replace(dest)
                print(f'[{done}/{len(jobs)}]',row['dataset'],row['d'],row['mode'],row['width'],
                      row['proof_B'],round((row['generate_ns']+row['verify_ns'])/1e9,2),'s',flush=True)
        except BaseException:
            for f in work:
                f.cancel()
            raise
    (a.out/'FINISHED.txt').write_text('complete\n',encoding='utf8')


if __name__=='__main__':
    main()
