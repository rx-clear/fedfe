"""Single-process cost measurements for the fixed-range medical experiments."""
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import platform
from time import perf_counter_ns, process_time_ns
from importlib.metadata import version

from fedfe.core.output_data import save
from fedfe.paths import CONFIGS, RUNS
from fedfe.sources import crypto_modules

DATASETS = ('BreastMNIST','PneumoniaMNIST','VesselMNIST3D')
LAYOUTS = (('coord',1), ('linear',32), ('joint',32))


def clock(fn, *args, **kwargs):
    cpu = process_time_ns()
    start = perf_counter_ns()
    result = fn(*args, **kwargs)
    return result, perf_counter_ns()-start, process_time_ns()-cpu


def setup_measurement(p):
    (system, _), setup, scpu = clock(p.setup_system)
    reg, enroll, ecpu = clock(p.register_clients, system)
    stores = [p.LocalSlots(i) for i in p.U]
    _, fill, fcpu = clock(lambda: [store.fill(reg[2]) for store in stores])
    return dict(setup_ns=setup,setup_cpu_ns=scpu,registration_ns=enroll,registration_cpu_ns=ecpu,
                slots_ns=fill,slots_cpu_ns=fcpu,clients=len(stores))


def proof_measurement(bp, mode, width, values):
    pub, secret = bp.new_example(len(values), width, mode)
    pub = replace(pub, client=1)
    parts = {}
    (ct, proof), gen, gcpu = clock(bp.prove, pub, secret, values, timing=parts)
    ok, check, ccpu = clock(bp.verify,pub,ct,proof)
    if not ok or len(proof)!=bp.length(mode,len(values),width) or len(ct)!=48*len(values):
        raise ValueError('Invalid layout result')
    return dict(mode=mode,width=width,d=len(values),blocks=(len(values)+width-1)//width,
                generate_ns=gen,generate_cpu_ns=gcpu,**parts,proof_other_ns=gen-sum(parts.values()),
                verify_ns=check,verify_cpu_ns=ccpu,ct_B=len(ct),proof_B=len(proof),verified=1)


def micro(a, p, bp):
    fixtures = json.loads((CONFIGS/'fixtures.json').read_text(encoding='utf8'))
    setup_measurement(p)  # discard a warm-up
    setups = [dict(trial=i+1,**setup_measurement(p)) for i in range(a.setup_repeat)]
    save(a.out,'setup.csv',setups)
    for mode,width in LAYOUTS:
        proof_measurement(bp,mode,width,[1])
    logs = []
    for rep in range(a.repeat):
        for idx in range(3):
            ds = DATASETS[(rep+idx)%3]
            data = fixtures[ds]
            values = data['q'][0]
            off = (rep+DATASETS.index(ds))%3
            for order,(mode,width) in enumerate(LAYOUTS[off:]+LAYOUTS[:off],1):
                print(ds, rep+1, mode, flush=True)
                rec = proof_measurement(bp,mode,width,values)
                logs.append(dict(dataset=ds,trial=rep+1,order=order,client=1,seed=data['seed'],
                                 model_step=data['round'],scale=data['scale'],**rec))
                save(a.out,'proofs.csv',logs)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--part',choices=('micro','sessions'),required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--repeat',type=int,help='Full passes, defaults to 3 for micro and 1 for sessions')
    ap.add_argument('--setup-repeat',type=int,default=10)
    a = ap.parse_args()
    if a.repeat is None:
        a.repeat = 3 if a.part=='micro' else 1
    if min(a.setup_repeat,a.repeat)<1:
        ap.error('Positive repetition counts required')
    p, bp = crypto_modules()
    if a.part=='sessions':
        from experiments.cost_sessions import FIXTURES
        from fedfe.datasets import meddata
        for ds,_ in FIXTURES:
            meddata.ensure_file(ds)
    a.out.mkdir(parents=True,exist_ok=False)
    cfg = dict(part=a.part,repeat=a.repeat,setup_repeat=a.setup_repeat,protocol='review-v1',serial=True,
               python=platform.python_version(),system=platform.system(),machine=platform.machine(),
               cpu=platform.processor(),py_ecc=version('py-ecc'),affinity=len(os.sched_getaffinity(0))
               if hasattr(os,'sched_getaffinity') else os.cpu_count(),
               fixtures_sha256=hashlib.sha256((CONFIGS/'fixtures.json').read_bytes()).hexdigest(),
               block_sha256=hashlib.sha256(Path(bp.__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest(),
               protocol_sha256=hashlib.sha256(Path(p.__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest())
    (a.out/'config.json').write_text(json.dumps(cfg,indent=2)+'\n',encoding='utf8')
    if a.part=='micro':
        micro(a,p,bp)
    else:
        from experiments.cost_sessions import sessions
        sessions(a,p,bp)
    (a.out/'FINISHED.txt').write_text('complete\n',encoding='utf8')


if __name__=='__main__':
    main()
