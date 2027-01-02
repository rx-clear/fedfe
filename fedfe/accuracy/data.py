"""Use public splits. Data remain on the CPU until a batch is selected."""

import functools
import hashlib
import operator

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from fedfe.core.model import split_counts
from fedfe.datasets import meddata, vision
from fedfe.paths import ROOT

CORE = ("BreastMNIST", "MNIST", "CIFAR-10", "Fashion-MNIST", "PneumoniaMNIST", "VesselMNIST3D")
MED = tuple(
    x + "MNIST"
    for x in (
        "Path",
        "Chest",
        "Derma",
        "OCT",
        "Pneumonia",
        "Retina",
        "Breast",
        "Blood",
        "Tissue",
        "OrganA",
        "OrganC",
        "OrganS",
    )
) + tuple(x + "MNIST3D" for x in ("Organ", "Nodule", "Fracture", "Adrenal", "Vessel", "Synapse"))
TV = ("CIFAR-100", "KMNIST", "EMNIST", "SVHN", "USPS", "STL-10")
ALL = tuple(dict.fromkeys(CORE + MED + ("Digits", "WDBC") + TV))


def digest(*arrays):
    h = hashlib.sha256()
    for x in arrays:
        a = np.ascontiguousarray(x)
        h.update(str((a.shape, a.dtype)).encode())
        h.update(a.data)
    return h.hexdigest()


def load(ds, download=False):
    """Return train, validation (or None), and held-out test. No label remapping across splits."""
    if ds in vision.FILES:
        vision.ensure(ds, download)
        shape = (3, 32, 32) if ds == "CIFAR-10" else (1, 28, 28)
        a, b = [(x.reshape(-1, *shape), y) for x, y in vision.pools(ds)]
        return a, None, b
    if ds in MED:
        if ds in meddata.SETS:
            p = meddata.ensure_file(ds, download)
        else:
            from medmnist import INFO

            info = INFO[ds.lower()]
            p = ROOT / "data" / (ds.lower() + ".npz")
            if not p.exists() and download:
                from torchvision.datasets.utils import download_url

                download_url(info["url"], str(p.parent), filename=p.name, md5=info["MD5"])
            with p.open("rb") as f:
                if hashlib.file_digest(f, "md5").hexdigest() != info["MD5"]:
                    raise ValueError("MedMNIST archive checksum failed " + ds)
        pools = []
        with np.load(p, allow_pickle=False) as f:
            for name in ("train", "val", "test"):
                x, y = f[name + "_images"], f[name + "_labels"]
                if x.ndim == 3 or ds.endswith("3D"):
                    x = x[:, None]
                else:
                    x = x.transpose(0, 3, 1, 2)
                pools.append((x, y if ds == "ChestMNIST" else y.ravel()))
        return pools
    if ds in ("Digits", "WDBC"):
        from sklearn.datasets import load_breast_cancer, load_digits

        x, y = (load_digits if ds == "Digits" else load_breast_cancer)(return_X_y=True)
        if ds == "Digits":
            x = x.reshape(-1, 1, 8, 8) / 16.0
        else:
            y = 1 - y
        a, b = train_test_split(np.arange(len(y)), test_size=0.2, random_state=287, stratify=y)
        if ds == "WDBC":
            from sklearn.preprocessing import StandardScaler

            # normalization fitted below, after reserving the validation set
            a, v = train_test_split(a, test_size=0.1, random_state=290, stratify=y[a])
            x = StandardScaler().fit(x[a]).transform(x)
            return (x[a], y[a]), (x[v], y[v]), (x[b], y[b])
        return (x[a], y[a]), None, (x[b], y[b])
    if ds not in TV:
        raise ValueError(ds)
    from torchvision import datasets

    def read(train):
        kw = {"root": str(ROOT / "data" / "torchvision"), "download": download}
        if ds in ("STL-10", "SVHN"):
            kw["split"] = "train" if train else "test"
        else:
            kw["train"] = train
        if ds == "EMNIST":
            kw["split"] = "balanced"
        obj = getattr(datasets, ds.replace("-", ""))(**kw)
        x = np.asarray(obj.data)
        y = np.asarray(obj.labels if hasattr(obj, "labels") else obj.targets)
        if x.ndim == 3:
            x = x[:, None]
        elif x.shape[3] == 3:
            x = x.transpose(0, 3, 1, 2)
        return x, y

    return read(True), None, read(False)


def partition(y, z, seed, alpha):
    """Largest remainders for each class. For multilabel, stratify by positive count."""
    rng = np.random.default_rng(seed + 1000)
    if y.ndim == 2:
        y, z = y.sum(1), z.sum(1)
    n = int(max(y.max(), z.max())) + 1
    for _ in range(10000):
        p = np.full((n, 5), 0.2) if alpha == 0 else rng.dirichlet(np.full(5, alpha), size=n)
        counts = np.stack(
            [split_counts(m, r) for m, r in zip(np.bincount(y.astype(int), minlength=n), p)]
        )
        if min(counts.sum(0)) >= min(25, len(y) // 10):
            break
    else:
        raise ValueError("No feasible partition")
    parts = []
    for labels in (y, z):
        groups = [[] for _ in range(5)]
        for c, r in enumerate(p):
            idx = rng.permutation(np.flatnonzero(labels == c))
            for g, ix in zip(groups, np.split(idx, np.cumsum(split_counts(len(idx), r))[:-1])):
                g.extend(ix.tolist())
        # For very small validation sets, move one example from the largest site if needed.
        for g in groups:
            if not g:
                g.append(max(groups, key=len).pop())
        if sorted(functools.reduce(operator.iadd, groups, [])) != list(range(len(labels))):
            raise ValueError("Allocation mismatch")
        parts.append([np.array(g, dtype=np.int64) for g in groups])
    return parts


class Data:
    def __init__(self, ds, pools, seed, alpha, split):
        (x, y), val, (xt, yt) = pools
        if val is None:
            a, v = train_test_split(np.arange(len(y)), test_size=0.1, random_state=290, stratify=y)
            val = (x[v], y[v])
            x, y = x[a], y[a]
        if split == "val":
            xt, yt = val
        self.task = "multi" if y.ndim == 2 else ("ordinal" if ds == "RetinaMNIST" else "single")
        self.classes = y.shape[1] if self.task == "multi" else int(y.max()) + 1
        self.outputs = 1 if self.task != "multi" and self.classes == 2 else self.classes
        self.shape = x.shape[1:]
        self.train, self.test = partition(y, yt, seed, alpha)
        self.weights = np.array(list(map(len, self.train)), np.int64)
        self.signature = digest(x, y, xt, yt, *self.train, *self.test)
        self.x, self.y, self.xt, self.yt = [
            torch.as_tensor(np.ascontiguousarray(v)) for v in (x, y, xt, yt)
        ]

    def batch(self, idx, device, train=True):
        x, y = (self.x, self.y) if train else (self.xt, self.yt)
        a = x[idx].to(device, dtype=torch.float32)
        if x.dtype == torch.uint8:
            a.div_(255)
        return a, y[idx].to(device, dtype=torch.long)
