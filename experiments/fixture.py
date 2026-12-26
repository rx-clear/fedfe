"""Regenerate public first-round inputs from the selected datasets and dynamic logs."""
from pathlib import Path
import argparse
import csv
import json
from fedfe.paths import RESULTS
from hashlib import sha256
from fedfe.core.backend import init, md, model, np
from fedfe.datasets import vision
from fedfe.range_check.policy import first_fit, select, PROFILES, encode


def build(root, dest):
    results={}
    for ds in [*md.SETS,*vision.FILES]:
        multi=ds in vision.FILES
        vision.ensure(ds)
        sites,h,s,w=vision.init_vision(ds,101) if multi else init(ds,'non_iid',101)
        d,_=(vision.update10 if multi else model.local_updates)(sites,h,s)
        j=select([first_fit(v) for v in d],5)
        sc,lim=PROFILES[j-1]
        q=encode(d,sc)
        with (root/ds/'rounds.csv').open(encoding='utf-8-sig') as f:
            row=next(r for r in csv.DictReader(f) if r['seed']=='101' and r['round']=='1' and r['target']=='5')
        assert (lim,sc,int(abs(q).max()))==(31,int(row['scale']),int(row['max_abs_q'])) and lim==int(row['limit'])
        results[ds]=dict(seed=101,round=1,scale=sc,limit=lim,dim=h.size,w=w.tolist(),q=q.tolist(),
                         model_hash=sha256(h.astype('>f8').tobytes()).hexdigest())
        print(ds,h.size,sc,w.sum(),abs(q).max(),flush=True)
    Path(dest).write_text(json.dumps(results,sort_keys=True,indent=1)+'\n')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, nargs="?", help="Optional original experiment directory")
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    ref = RESULTS / "dynamic" if args.project is None else args.project / "results"
    if (ref / "dynamic").is_dir():
        ref = ref / "dynamic"
    build(ref, args.dest)

if __name__ == "__main__":
    main()
