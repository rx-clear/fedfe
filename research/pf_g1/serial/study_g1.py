"""Run at repository root. All participants are simulated. Public fixtures only."""
import os
for env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[env] = "1"
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from multiprocessing import get_context
import argparse
import csv
import json
import platform

import numpy as np
from fedfe.core import model
from fedfe.datasets import meddata
from fedfe.range_check import fixed31
from experiments.pf_fedfe import plan, fixtures, expected, digest, CASES
from fedfe.crypto.pf_fedfe import responders
from pf_g1 import identities, pairing_guard, run, require

SIGNERS = None
DS = ("BreastMNIST", "PneumoniaMNIST", "VesselMNIST3D")


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def init():
    global SIGNERS
    SIGNERS = identities()
    with pairing_guard():
        fx = fixtures()["BreastMNIST"]
        require(run(fx, SIGNERS)[0] == expected(fx), "warm up")


def first(job):
    ds, trial = job
    fx = fixtures()[ds]
    with pairing_guard():
        z, r = run(fx, SIGNERS)
    require(z == expected(fx) and r["key_rows"] == 2 and r["valid"] == 5, "first-round mismatch")
    return dict(dataset=ds, trial=trial, dim=fx["dim"], scale=fx["scale"],
                sum_sha256=digest(z), max_abs_error=0, **r)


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("first","training","faults"))
    parser.add_argument("out", type=Path, help="directory for new records")
    args = parser.parse_args()
    root = args.out
    root.mkdir(exist_ok=True, parents=True)
    dest = root / (args.action + ".csv")
    require(not dest.exists(), "Use a fresh output path")
    if args.action == "faults":
        init()
        rows = faults()
    else:
        with ProcessPoolExecutor(3, mp_context=get_context("spawn"), initializer=init) as pool:
            if args.action == "first":
                rows = list(pool.map(first, plan()))
            else:
                rows = [r for group in pool.map(train, DS) for r in group]
    require(len({r["session"] for r in rows})==len(rows), "reused session")
    write(dest, rows)
    info = dict(python=platform.python_version(), platform=platform.platform(), proof_backend="pyblst",
                versions={name:version(name) for name in ("numpy","cryptography","py-ecc","pyblst","scipy")},
                input_sha256=sha256(Path("configs/fixtures.json").read_bytes()).hexdigest(),
                jobs=1 if args.action=="faults" else 3, pairing_guard=True, transport="in_process",
                rows=len(rows), sha256=sha256(dest.read_bytes()).hexdigest())
    dest.with_suffix(".json").write_text(json.dumps(info,indent=2)+"\n")
    print(dest, len(rows), "PASS", flush=True)


if __name__ == "__main__":
    main()
