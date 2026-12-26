"""MedMNIST adapter for the binary classifier in rx-clear/fedfe."""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

from pathlib import Path
from functools import lru_cache
import hashlib
import sys
import urllib.request
import numpy as np
from scipy.sparse import csr_matrix

COMMIT = "aca08a3214123863c5922bbf8f9728924c8b81e5"
ROOT = Path(__file__).resolve().parent
SRC = Path(os.environ.get("FEDFE_ROOT", ROOT / "src")).resolve()
DATA = Path(os.environ.get("MEDMNIST_ROOT", ROOT / "data")).resolve()
HASHES = {
    "model.py": "06219074476b10d093f1ed84f6935c562bd569818db001164885168e71b33ebc",
    "study.py": "0249632e17ddad0d7271567d1515fe35a25ea33a3d24ae601923525eba475ea4",
    "fedavg.py": "a31b249d7caa8ed02eb15685194e84e4b312753be2a87d0bdca9107e210fa711",
    "output_data.py": "9c88737a6ac7ba76e37e9e1ac67b1d1428e53925576af2562ea4a6ddbeaef040",
    "protocol.py": "36a514fd61a92ca7edebba65cd5565a0a24bc585fb82e5d9e0234845c60c8c3d",
    "block_proof.py": "e481b3fc7bae2e606546f5b7631eece7e9ed2865d2e08cf81890ff7b824068af",
}
# Expected train/validation/test counts, official MD5 and SHA256 of the original NPZ.
SETS = {
    "BreastMNIST": ((546,78,156), "750601b1f35ba3300ea97c75c52ff8f6",
        "3a22d2a4625e7dd8903f0f59030e81a3d0c222bece2e5e10927456cb50efdec1"),
    "PneumoniaMNIST": ((4708,524,624), "28209eda62fecd6e6a2d98b1501bb15f",
        "e1792d3f03751cb101e99f19a63b3c1941436c988665f47853417b05be250cd8"),
    "VesselMNIST3D": ((1335,191,382), "b41fd4f7e7e2feedddb201585ecafa1b",
        "cc00c6b0869bf1f68cf7c13e52e8585eb2f38991acab5ad7abe1af1814a83206"),
}

def verify(ok, reason):
    if not ok:
        raise ValueError(reason)

def setup():
    for name, digest in HASHES.items():
        path = SRC / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Set FEDFE_ROOT to a checkout of {COMMIT}.")
        raw = path.read_bytes().replace(b"\r\n", b"\n")
        verify(hashlib.sha256(raw).hexdigest() == digest, f"Unexpected version of {name}")
    sys.path.insert(0, str(SRC))

def ensure_file(ds, download=False):
    path = DATA / (ds.lower()+".npz")
    if not path.exists() and download:
        DATA.mkdir(exist_ok=True, parents=True)
        url = "https://zenodo.org/records/10519195/files/" + path.name + "?download=1"
        with urllib.request.urlopen(url, timeout=120) as response:
            payload = response.read(6_000_000)
        verify(hashlib.sha256(payload).hexdigest() == SETS[ds][2], f"Unverified download of {ds}")
        path.write_bytes(payload)
    raw = path.read_bytes()
    verify(hashlib.md5(raw,usedforsecurity=False).hexdigest()==SETS[ds][1] and
           hashlib.sha256(raw).hexdigest()==SETS[ds][2], f"Digest mismatch for {ds}")
    return path

@lru_cache(maxsize=1)
def arrays(ds):
    sizes = SETS[ds][0]
    dims = (28,28,28) if ds.endswith("3D") else (28,28)
    pools = []
    with np.load(ensure_file(ds), allow_pickle=False) as f:
        for name, size in zip(("train","val"),sizes[:2],strict=True):
            x = f[name+"_images"]
            y = f[name+"_labels"].reshape(-1)
            verify(x.shape==(size,*dims) and x.dtype==np.uint8 and y.size==size, "Bad dimensions")
            verify(np.array_equal(np.unique(y),[0,1]), "Expected binary task")
            x = x.reshape(size,-1)
            if ds.endswith("3D"):
                # Lossless sparse storage for binary 28^3 masks. No voxel subsampling.
                x = csr_matrix(x,dtype=np.float64)
                x.data /= 255.
            else:
                x = x.astype(np.float64) / 255.
            pools.append((x, y.astype(np.int64)))
    return pools

def make_data(ds, split, seed, full_pool=True, alpha=.5):
    """Keep the official train/validation boundary and use FedFE's allocation rule within each."""
    from model import N, split_counts
    verify(N==5 and split in ("iid","non_iid") and alpha>0, "Invalid parameters")
    (X,y),(Xt,yt) = arrays(ds)
    rng = np.random.default_rng(seed + 1000)
    for _ in range(10000):
        p = (np.full((2,N),1/N) if split=="iid" else rng.dirichlet(np.full(N,alpha),size=2))
        counts = np.stack([split_counts(int((y==c).sum()),q) for c,q in enumerate(p)])
        if counts.sum(axis=0).min()>=25:
            break
    else:
        raise ValueError("No feasible assignment")
    indices = []
    for labels in (y,yt):
        sites = [[] for _ in range(N)]
        for c,q in enumerate(p):
            ids = rng.permutation(np.flatnonzero(labels==c))
            parts = np.split(ids,np.cumsum(split_counts(len(ids),q))[:-1])
            for site,part in zip(sites,parts,strict=True):
                site.extend(part.tolist())
        verify(sorted(sum(sites,[]))==list(range(len(labels))) and all(sites),"Partition error")
        indices.append(sites)
    return [(X[a],y[a],Xt[b],yt[b]) for a,b in zip(*indices,strict=True)]

def binary_init(local, ds, seed):
    from model import initial
    verify(ds in SETS, "Unsupported dataset")
    # Only selects the 1-output sigmoid head. All inputs come from make_data above.
    return initial(local,"WDBC",seed)
