"""Recompute fixed-scale controls on the archived reviewed trajectory.
Uses the current checkout and the same cached datasets as the training commands.
The algorithm uses no network. Calculations use the same preceding model as
the reviewed trajectory and never feed a fixed-scale increment into training.
"""
import os, argparse, csv
from pathlib import Path
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
from concurrent.futures import ProcessPoolExecutor

from fedfe.paths import RESULTS, RUNS
TASKS = ("BreastMNIST","PneumoniaMNIST","VesselMNIST3D")
SCALES = (64,128,256,512)
def run(job):
    task, seeds = job
    from fedfe.core.backend import init, model, np
    out=[]
    for seed in seeds:
        sites,head,state,w=init(task,"non_iid",seed)
        for step in range(1,51):
            delta,local=model.local_updates(sites,head,state)
            # In the target study all five contribute at the common warm-up.
            # For steps 2-50, clients 1-4 contribute after client 5 fails.
            count=5 if step==1 else 4
            d,weights=delta[:count],w[:count]
            assert d.shape==(count,16) and np.isfinite(d).all()
            mass=int(sum(weights))
            row=dict(dataset=task,seed=seed,step=step)
            true_sum=weights @ d / mass
            feasible=[]
            for s in SCALES:
                q=np.rint(d*s).astype(np.int64)
                ok=bool(np.all(np.abs(q)<=31))
                row[f"fit_{s}"]=int(ok)
                row[f"local_mae_{s}"]=float(np.abs(q/s-d).mean()) if ok else ""
                row[f"aggregate_mae_{s}"]=float(np.abs((weights @ q)/(s*mass)-true_sum).mean()) if ok else ""
                if ok:
                    feasible.append(s)
            if not feasible:
                raise ValueError("No common scale")
            scale=max(feasible)
            row["reviewed"]=scale
            if step>1:
                out.append(row)
            z=weights @ np.rint(d*scale).astype(np.int64)
            head=head+(z/(mass*scale)).reshape(head.shape)
            state=[local[i] if i<count else state[i] for i in range(5)]
    return out

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--jobs",type=int,default=2)
    a.add_argument("--out",type=Path,default=RUNS/"fixed_replay.csv")
    opt=a.parse_args()
    if opt.out.exists() or opt.out.resolve().is_relative_to(RESULTS.resolve()):
        a.error("Choose a new CSV outside results/")
    if not __debug__: raise RuntimeError("Do not use -O.")
    oracle = {}
    for task in TASKS:
        with (RESULTS / "blocksys" / "review" / task / "rounds.csv").open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row["case"] == "reviewed" and int(row["step"]) > 1:
                    key = (row["dataset"], int(row["seed"]), int(row["step"]))
                    assert key not in oracle
                    oracle[key] = row
    with ProcessPoolExecutor(max_workers=opt.jobs) as ex:
        rows=[]
        for group in ex.map(run,[(task,range(i,i+5)) for task in TASKS for i in range(101,131,5)]):
            for r in group:
                target=oracle.pop((r["dataset"],r["seed"],r["step"]))
                s=r["reviewed"]
                assert s==int(target["final"])==int(target["oracle"])
                assert abs(r[f"local_mae_{s}"]-float(target["mae_final"])) < 1e-11
                rows.append(r)
            print("Checked",len(rows),"matched inputs",flush=True)
    assert len(rows)==4410 and not oracle
    opt.out.parent.mkdir(parents=True,exist_ok=True)
    with opt.out.open("x",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
if __name__=="__main__": main()
