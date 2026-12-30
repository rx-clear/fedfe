"""Two additional public MedMNIST runs through the unchanged packed PF candidate."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key] = "1"
from pathlib import Path
from hashlib import sha256
import csv
import argparse
import numpy as np
from experiments.pf_fedfe import CASES, call_pf, digest, no_pairing_imports
from fedfe.core import model
from fedfe.datasets import meddata
from fedfe.crypto.sum_bench import parameters
from fedfe.range_check import fixed31
from fedfe.analysis.analyse import check


def fingerprint(h):
    return sha256(h.astype(">f8").tobytes()).hexdigest()


def trace(ds, n):
    sites = meddata.make_data(ds, "iid", 101)
    h, states = meddata.binary_init(sites, ds, 101)
    w = [len(y) for _, y, _, _ in sites]
    for t in range(1, 51):
        before = fingerprint(h)
        delta, new = model.local_updates(sites, h, states)
        batch = fixed31.encode_round(delta)
        check(batch.accepted().all() and batch.clipped == 0 and batch.limit==31, "encoding")
        case = CASES[(t-1) % 4]
        fx = dict(model_hash=before, round=t, w=w, q=batch.values.tolist(), scale=batch.scale)
        values, stats = call_pf(fx, n, case, t-1)
        no_pairing_imports()
        h = h + (np.asarray(values)/(sum(w)*batch.scale)).reshape(h.shape)
        states = new
        yield dict(dataset=ds, step=t, case=case, before=before, after=fingerprint(h),
                   weight=sum(w), scale=batch.scale, sum_sha256=digest(values),
                   **model.evaluate(sites, h, states), **stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    n = parameters()[0]
    with args.out.open("x", newline="", encoding="utf8") as f:
        writer = None
        for ds in ("PneumoniaMNIST", "VesselMNIST3D"):
            for row in trace(ds, n):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                if row["step"]%10==0:
                    f.flush()
                    print(ds, row["step"], flush=True)
