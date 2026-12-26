"""Load only the pinned plaintext training dependencies."""
from types import SimpleNamespace

from fedfe.datasets import meddata as md
import numpy as np
from fedfe.sources import training_modules

model, study = training_modules()
opts=SimpleNamespace(epochs=3,batch_size=0,lr=.1,mu=.1,rounds=50)

def init(ds, split, seed):
    local=md.make_data(ds,split,seed)
    h,states=md.binary_init(local,ds,seed)
    w=np.array([len(d[1]) for d in local], dtype=np.int64)
    return local,h,states,w
