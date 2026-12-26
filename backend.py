"""Load only the pinned plaintext training dependencies."""
import meddata as md
import sys
import hashlib

def setup():
    for f in ['model.py', 'study.py', 'fedavg.py', 'output_data.py']:
        raw = (md.SRC/f).read_bytes().replace(b'\r\n', b'\n')
        md.verify(hashlib.sha256(raw).hexdigest()==md.HASHES[f], 'Incorrect source '+f)
    sys.path.insert(0,str(md.SRC))

setup()
import model, study
import numpy as np
from types import SimpleNamespace
opts=SimpleNamespace(epochs=3,batch_size=0,lr=.1,mu=.1,rounds=50)

def init(ds, split, seed):
    local=md.make_data(ds,split,seed)
    h,states=md.binary_init(local,ds,seed)
    w=np.array([len(d[1]) for d in local], dtype=np.int64)
    return local,h,states,w
