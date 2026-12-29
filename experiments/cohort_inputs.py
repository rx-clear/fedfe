"""Disjoint training partitions for the single-round roster benchmark."""
from pathlib import Path
import argparse
import hashlib
import json

from fedfe.paths import CONFIGS

TASKS = ('BreastMNIST','PneumoniaMNIST','VesselMNIST3D')
SIZES = (5,10,20,30,50)
INPUTS = CONFIGS/'cohort_inputs.json'
SEED = 101


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def partition(labels,n,seed):
    """Reserve four examples per client; split the rest per class by Dirichlet(.5)."""
    import numpy as np
    from fedfe.core.backend import model
    rng = np.random.default_rng(seed+1000)
    indices = rng.permutation(len(labels))
    if len(indices)<4*n:
        raise ValueError('Fewer than four training samples per site')
    parts = indices[:4*n].reshape(n,4).tolist()
    rest = indices[4*n:]
    for c in (0,1):
        subset = rest[labels[rest]==c]
        counts = model.split_counts(len(subset),rng.dirichlet(np.full(n,.5)))
        for group,take in zip(parts,np.split(subset,counts.cumsum()[:-1]),strict=True):
            group.extend(take.tolist())
    if sorted(i for part in parts for i in part)!=list(range(len(labels))):
        raise ValueError('Parts overlap or do not span the full training split')
    return parts


def regenerate():
    from fedfe.core.backend import md,model,np
    from fedfe.range_check.fixed31 import encode,first_fit,SCALES
    cases = []
    for ds in TASKS:
        (X,y),_ = md.arrays(ds)
        for n in SIZES:
            ids = partition(y,n,SEED)
            sites = [(X[ix],y[ix],None,None) for ix in ids]
            head,local = md.binary_init(sites,ds,SEED)
            delta,_ = model.local_updates(sites,head,local)
            reports = [first_fit(r) for r in delta]
            md.verify(max(reports)<=len(SCALES),'Unencodable participant')
            s = SCALES[max(reports)-1]
            t = SCALES[max(reports[:-1])-1]
            q = encode(delta,s)
            q2 = encode(delta[:-1],t)
            md.verify(abs(q).max()<=31 and abs(q2).max()<=31,'Out of range')
            cases.append(dict(dataset=ds,n=n,seed=SEED,partition_sha256=digest(ids),
                              head=head.tolist(),weights=list(map(len,ids)),reports=reports,
                              scale=s,final_scale=t,q=q.tolist(),retry_q=q2.tolist() if s!=t else []))
    return cases


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path)
    a = ap.parse_args()
    cases = regenerate()
    if a.out:
        with a.out.open('x',encoding='utf8') as f:
            f.write('[\n'+',\n'.join(json.dumps(r) for r in cases)+'\n]\n')
    elif cases!=json.loads(INPUTS.read_text(encoding='utf8')):
        raise ValueError('First-round inputs differ')
    for r in cases:
        print(r['dataset'],r['n'],r['scale'],r['final_scale'],sum(r['weights']),min(r['weights']),max(r['weights']))
    print('PASS',len(cases),'independent training partitions')


if __name__=='__main__':
    main()
