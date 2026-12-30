"""Run at repository root. All participants are simulated. Public fixtures only."""
import os
for env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[env] = "1"
from hashlib import sha256
from pathlib import Path
import argparse
import csv
import json

import numpy as np
from fedfe.core import model
from fedfe.datasets import meddata
from fedfe.range_check import fixed31
from experiments.pf_fedfe import fixtures, expected, digest, CASES
from fedfe.crypto.pf_fedfe import responders
from pf_parallel import identities, pairing_guard, run as aggregate, require, bp
from pf_workers import Workers
from experiments.review_crypto import FIXTURES
from fedfe.core.backend import init as init_case
from fedfe.range_check.review import ScaleReview
from time import perf_counter

SIGNERS = None
DS = ("BreastMNIST", "PneumoniaMNIST", "VesselMNIST3D")


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)



def run(fx,signers,**options):
    return aggregate(fx,signers,workers=POOL,schedule="both",**options)


def fingerprint(head):
    return sha256(head.astype(">f8").tobytes()).hexdigest()


def train(ds):
    sites = meddata.make_data(ds, "iid", 101)
    w = [len(y) for _,y,_,_ in sites]
    head, private = meddata.binary_init(sites, ds, 101)
    baseline, priv0 = meddata.binary_init(sites, ds, 101)
    rows = []
    with pairing_guard():
        for step in range(1, 51):
            delta, next_priv = model.local_updates(sites, head, private)
            batch = fixed31.encode_round(delta)
            require(batch.accepted().all() and batch.clipped == 0 and batch.limit == 31, "range")
            fx = dict(q=batch.values.tolist(), w=w, round=step, model_hash=fingerprint(head),
                      scale=int(batch.scale), limit=31)
            case = CASES[(step-1) % 4]
            live = tuple(1+i for i in responders(case, step-1))
            z, stats = run(fx, SIGNERS, live=live, delay=(case=="repair"))
            require(z == expected(fx) and stats["mass"] == sum(w) and stats["key_rows"] == 2, "sum")
            require(stats["valid"] == len(live) and stats["resends"] == int(case=="repair"), "schedule")
            head = head + (np.asarray(z)/(stats["mass"]*batch.scale)).reshape(head.shape)
            private = next_priv
            ref_delta, ref_priv = model.local_updates(sites, baseline, priv0)
            ref_batch = fixed31.encode_round(ref_delta)
            baseline, priv0, valid = fixed31.apply_personal(baseline, priv0, ref_priv, np.asarray(w), ref_batch)
            metrics = model.evaluate(sites, head, private)
            require(valid.all() and fingerprint(head)==fingerprint(baseline) and
                    metrics==model.evaluate(sites, baseline, priv0), "trajectory")
            rows.append(dict(dataset=ds, step=step, case=case, before=fx["model_hash"],
                             after=fingerprint(head), reference=fingerprint(baseline), dim=len(z),
                             sum_sha256=digest(z), scale=batch.scale, max_abs_error=0, **metrics, **stats))
            if step % 10 == 0:
                print(ds, "checked", step, flush=True)
    return rows


def faults():
    scenarios = (
        ("drop_after_freeze", dict(live=(1,2,3), delay=True), "ok", (1,2,3,4,5)),
        ("below_threshold", dict(live=(1,2)), "threshold_stop", (1,2,3,4,5)),
        ("reject_one_proof", dict(invalid=(5,), live=(1,2,3)), "ok", (1,2,3,4)),
        ("reject_two_proofs", dict(invalid=(4,5)), "admission_stop", (1,2,3)),
        ("reject_invalid_share", dict(bad_share=(5,)), "ok", (1,2,3,4)),
        ("reject_bad_reply_spare", dict(bad_response=(3,), live=(1,2,3,4)), "ok", (1,2,3,4,5)),
        ("reject_bad_reply_stop", dict(bad_response=(3,), live=(1,2,3)), "response_stop", (1,2,3,4,5)),
        ("invalid_delayed_share", dict(bad_delayed=True, live=(1,2,3), delay=True), "repair_stop", (1,2,3,4,5)),
    )
    rows = []
    with pairing_guard():
        for ds in DS:
            fx = fixtures()[ds]
            for name, opt, status, members in scenarios:
                z, r = run(fx, SIGNERS, **opt)
                require(r["outcome"]==status and r["admitted"]==" ".join(map(str,members)), name)
                mass = sum(fx["w"][i-1] for i in members)
                require(r["mass"]==mass, "mass")
                if status=="ok":
                    ref = tuple(sum(fx["w"][i-1]*col[i-1] for i in members) for col in zip(*fx["q"]))
                    require(z==ref and r["key_rows"]==2 and r["valid"]>=3, name)
                else:
                    require(z is None and r["key_rows"]==0, name)
                    if status!="response_stop":
                        require(r["sent"]==0, name)
                rows.append(dict(dataset=ds, case=name, expected=status,
                                 sum_sha256=digest(z) if z is not None else "", **r))
    return rows


def scenario(name):
    ds, seed, fail_retry = FIXTURES[name]
    sites, head, private, w = init_case(ds, "non_iid", seed)
    updates, temp = model.local_updates(sites, head, private)
    head, private, valid = fixed31.apply_personal(head, private, temp, w, fixed31.encode_round(updates))
    require(valid.all(), "warm up")
    delta, _ = model.local_updates(sites, head, private)
    delta.setflags(write=False)
    review = ScaleReview(fixed31.encode_round(delta, proof=True).reports)
    signers = identities()
    rows = []
    for no in (1, 2):
        members, scale = review.members, review.scale
        # Keep the global indexing, only listed members participate.
        rows_q = [fixed31.encode(delta[i-1], scale).tolist() if i in members else [0]*head.size
                  for i in range(1, 6)]
        fx = dict(q=rows_q, w=w.tolist(), model_hash=fingerprint(head), round=2, scale=int(scale))
        bad = (5,) if no==1 else ((4,) if fail_retry else ())
        with pairing_guard():
            value, r = run(fx, signers, invalid=bad, review=review)
        require(r["admitted"]==" ".join(str(i) for i in members if i not in bad), "admission")
        if review.state=="release":
            gold = fixed31.encode_round(delta[:4], proof=True)
            truth = tuple(map(int,w[:4] @ gold.values))
            require(value==truth and scale==gold.scale and r["mass"]==sum(w[:4]), "output mismatch")
            require(r["sent"]==4 and r["key_rows"]==2 and not fail_retry, "release")
        else:
            require(value is None and r["sent"]==r["key_rows"]==0, "premature release")
        rows.append(dict(fixture=name, dataset=ds, seed=seed, attempt=no, scale=scale,
                         roster=" ".join(map(str,members)), action=review.state,
                         checked_coordinates=len(value) if value is not None else 0, **r))
        if review.state!="retry":
            break
    require(review.state==("abort" if fail_retry else "release"), "unexpected terminal state")
    require(len(rows)==(1 if name=="vessel" else 2), "attempt count")
    require(len({row["session"] for row in rows})==len(rows), "session reuse")
    return rows


def cross_check():
    """Compare identical proof bytes with two verifiers, with invalid signed fixtures too."""
    records=[]
    for ds, bad, source in (("BreastMNIST",(2,),"serial"), ("MNIST",(5,),"both")):
        trace={}
        fx=fixtures()[ds]
        with pairing_guard():
            z,stats = aggregate(fx,SIGNERS,invalid=bad,workers=POOL,schedule=source,trace=trace)
            members=tuple(trace["pub"])
            expected_members=tuple(i for i in members if i not in bad)
            answer=tuple(sum(fx["w"][i-1]*col[i-1] for i in expected_members) for col in zip(*fx["q"]))
            require(z==answer and stats["key_rows"]==2 and stats["valid"]==4,"cross-check reference")
            buf=trace["generated"]
            pub=trace["pub"]
            if source=="serial":
                serial=trace["verdicts"]
                parallel=POOL.verify(members,pub,buf)
            else:
                parallel=trace["verdicts"]
                serial={i:bp.verify(pub[i],*buf[i][:2]) for i in members}
            for i in members:
                require(serial[i]==parallel[i]==(i not in bad), "verdict mismatch")
                records.append(dict(dataset=ds,dim=fx["dim"],client=i,generated_by=source,
                                    payload_sha256=sha256(buf[i][0]+buf[i][1]).hexdigest(),
                                    expected=int(i not in bad),serial=int(serial[i]),parallel=int(parallel[i])))
        print("crosscheck",ds,flush=True)
    return records


def main():
    global SIGNERS, POOL
    parser=argparse.ArgumentParser(description="Use public MedMNIST and the four registered review cases")
    parser.add_argument("out",type=Path)
    root=parser.parse_args().out
    root.mkdir(parents=True,exist_ok=False)
    SIGNERS=identities()
    with Workers() as POOL:
        start=perf_counter()
        write(root/"faults.csv",faults())
        write(root/"review.csv",[row for name in FIXTURES for row in scenario(name)])
        write(root/"cross.csv",cross_check())
        training=[]
        for ds in DS:
            training.extend(train(ds))
            write(root/"training.csv",training)
        require(len({row["session"] for row in training})==150,"sessions")
        print("complete",round(perf_counter()-start,3),flush=True)


if __name__=="__main__":
    main()
