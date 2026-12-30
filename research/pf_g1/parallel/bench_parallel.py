"""Five parties, identical public first rounds, fresh keys each time. Independent sessions run sequentially."""
import os
for env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[env]="1"
from pathlib import Path
from hashlib import sha256
from time import perf_counter
from random import Random
from importlib.metadata import version
import csv
import argparse
import json
import platform

from pf_workers import Workers, MODES
from pf_parallel import run, require, identities, pairing_guard
from experiments.pf_fedfe import expected, fixtures, digest


def order():
    # For each of six datasets use one random order and its exact reverse.
    rng=Random(101)
    sets=list(fixtures())
    rng.shuffle(sets)
    first={}
    for ds in sets:
        first[ds]=list(MODES)
        rng.shuffle(first[ds])
        yield ds,1,first[ds]
    rng.shuffle(sets)
    for ds in sets:
        yield ds,2,list(reversed(first[ds]))


def call(ds, trial, position, mode, pool, keys):
    data = fixtures()[ds]
    start=perf_counter()
    with pairing_guard():
        output, stats = run(data,keys,workers=pool,schedule=mode)
    elapsed=(perf_counter()-start)*1000
    require(output==expected(data) and stats["valid"]==5 and stats["key_rows"]==2
            and stats["admitted"]=="1 2 3 4 5" and stats["mass"]==sum(data["w"]), "bad result")
    return dict(dataset=ds,dim=data["dim"],trial=trial,position=position,
                sum_sha256=digest(output),max_error=0,outer_ms=elapsed,**stats)


def save(path,rows):
    with path.open("w",newline="",encoding="utf8") as fh:
        user=csv.DictWriter(fh,fieldnames=list(rows[0]))
        user.writeheader()
        user.writerows(rows)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    args=p.parse_args()
    root=args.out
    root.mkdir(parents=True,exist_ok=False)
    keys=identities()
    with Workers() as pool:
        meta=dict(python=platform.python_version(),platform=platform.platform(),cpus=os.cpu_count(),
                  versions={k:version(k) for k in ("pyblst","py-ecc","cryptography","numpy")},
                  startup_ms=pool.startup_ms,worker_processes=pool.process_count,per_role=5,
                  fixture_sha256=sha256(Path("configs/fixtures.json").read_bytes()).hexdigest(),
                  file_sha256={k:sha256(Path(k).read_bytes()).hexdigest() for k in
                               ("pf_parallel.py","pf_workers.py","bench_parallel.py","fedfe/crypto/block_proof.py")})
        (root/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
        warm=[call("BreastMNIST",0,j,m,pool,keys) for j,m in enumerate(("both","serial"),1)]
        save(root/"warm.csv",warm)
        print("warmup",pool.startup_ms, [x["wall_ms"] for x in warm],flush=True)
        rows=[]
        for ds,trial,seq in order():
            for pos,mode in enumerate(seq,1):
                r=call(ds,trial,pos,mode,pool,keys)
                rows.append(r)
                save(root/"raw.csv",rows)
                print(len(rows),ds,trial,mode,round(r["wall_ms"],1),flush=True)
        require(len({r["session"] for r in rows+warm})==50,"repeated session")
        print("PASS",flush=True)

if __name__=="__main__":
    main()
