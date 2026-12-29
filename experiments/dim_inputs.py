"""First-round public-data test vectors for the proof-size experiments."""
import argparse
import hashlib
import json
from pathlib import Path

from fedfe.paths import CONFIGS

TASKS = ('BreastMNIST','PneumoniaMNIST','VesselMNIST3D')
DIMS = (16,32,64,128,256)
WIDTHS = (8,16,32,64)
VECTORS = CONFIGS/'dimension_vectors.json'


def sha_file(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()


def fingerprint(values):
    return hashlib.sha256(json.dumps(values,separators=(',',':')).encode()).hexdigest()


def regenerate():
    from fedfe.core.backend import md, model, np
    from fedfe.range_check.fixed31 import encode_round

    old = json.loads((CONFIGS/'fixtures.json').read_text(encoding='utf8'))
    seed = 101
    cases = []
    for ds in TASKS:
        local = md.make_data(ds,'non_iid',seed)
        p = local[0][0].shape[1]
        for d in DIMS:
            rng = np.random.default_rng(seed+2000)
            def glorot(m,k):
                return rng.uniform(-1.,1.,(m,k))*np.sqrt(6./(m+k))
            # Same initialization and site_step as model.initial, varying only
            # the number of hidden features and the resulting binary head.
            A,head = glorot(p,d),glorot(d,1)
            priv = [(A.copy(),np.zeros(d),np.zeros(1)) for _ in local]
            delta,_ = model.local_updates(local,head,priv)
            batch = encode_round(delta,proof=True)
            md.verify(batch.accepted().all() and batch.clipped==0,'Not all five clients fit')
            if d==16:
                md.verify(batch.values.tolist()==old[ds]['q'] and batch.scale==old[ds]['scale'],
                          '16-dimensional inputs differ from the reference experiment')
            cases.append(dict(dataset=ds,d=d,seed=seed,client=1,step=1,scale=batch.scale,
                              values=batch.values[0].tolist()))
    return cases


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,help='Write a new JSON instead of comparing to the bundled JSON')
    a = ap.parse_args()
    cases = regenerate()
    if a.out:
        with a.out.open('x',encoding='utf8') as f:
            f.write(json.dumps(cases,indent=1)+'\n')
    elif cases!=json.loads(VECTORS.read_text(encoding='utf8')):
        raise ValueError('Vector mismatch')
    print('PASS',len(cases),'medical model inputs; all 16-D cases match the earlier five-client data')


if __name__=='__main__':
    main()
