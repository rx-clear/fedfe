"""Fixed budget, full participation. Personal parameters remain on their own site."""

import copy
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .components import COMPONENTS
from .gaussian import apply_float
from .protocol import ALL, QUANT, aggregate

HEAD = ("FloatHead", *QUANT)
ROBUST = ("ARC-Trim", "Median", "TrimmedMean", "Krum", "Multi-Krum", "RFA")
EXTRA = ("Ditto", "FedALA", "FedPAC", "FedGH", "FedClassAvg")
METHODS = (
    *HEAD,
    "Local",
    "FedAvg",
    "FedProx",
    "FedPer",
    "FedRep",
    "FedBN",
    "FedBABU",
    "SCAFFOLD",
    "FedAdam",
    "FedNova",
    "FedAWA",
    "FedLWS",
    *EXTRA,
    *ROBUST,
)


class Model(nn.Module):
    def __init__(self, shape, k, kind):
        super().__init__()
        if kind == "light":
            self.base = nn.Sequential(nn.Flatten(), nn.Linear(math.prod(shape), 16), nn.Tanh())
        elif kind == "resnet18":
            if len(shape) != 3:
                raise ValueError("ResNet-18 needs 2D images")
            from torchvision.models import resnet18

            self.base = resnet18(weights=None)
            self.base.conv1 = nn.Conv2d(shape[0], 64, 3, 1, 1, bias=False)
            self.base.maxpool = nn.Identity()
            self.base.fc = nn.Sequential(nn.Linear(512, 16), nn.Tanh())
        elif kind in ("cnn", "cnn3d"):
            if len(shape) != (4 if kind == "cnn3d" else 3):
                raise ValueError("CNN input shape")
            conv, norm, pool, gap = (
                (nn.Conv3d, nn.BatchNorm3d, nn.MaxPool3d, nn.AdaptiveAvgPool3d)
                if kind == "cnn3d"
                else (nn.Conv2d, nn.BatchNorm2d, nn.MaxPool2d, nn.AdaptiveAvgPool2d)
            )
            self.base = nn.Sequential(
                conv(shape[0], 16, 3, padding=1),
                norm(16),
                nn.ReLU(),
                pool(2),
                conv(16, 32, 3, padding=1),
                norm(32),
                nn.ReLU(),
                pool(2),
                gap(2),
                nn.Flatten(),
                nn.Linear(32 * 2 ** (len(shape) - 1), 16),
                nn.Tanh(),
            )
        else:
            raise ValueError(kind)
        self.head = nn.Linear(16, k)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.head(self.base(x))


def objective(out, y):
    if out.size(1) == 1 or y.ndim > 1:
        return F.binary_cross_entropy_with_logits(out, y.float().reshape_as(out))
    return F.cross_entropy(out, y)


def train_steps(m, batches, lr, phase="joint", anchor=None, mu=0.0, control=None, proto=None):
    m.train()
    for j, (x, y) in enumerate(batches):
        part = phase
        if phase == "staged":
            part = "base" if j == len(batches) - 1 else "head"
        if part == "head":
            m.base.eval()
        else:
            m.base.train()
        m.zero_grad(set_to_none=True)
        z = m.base(x)
        loss = objective(m.head(z), y)
        if proto is not None and part == "base":
            center, present = proto
            loss = loss + F.mse_loss(z, torch.where(present[y, None], center[y], z.detach()))
        loss.backward()
        with torch.no_grad():
            for name, p in m.named_parameters():
                if part != "joint" and not name.startswith(part + "."):
                    continue
                grad = p.grad
                if mu:
                    grad = grad + mu * (p - anchor[name])
                if control is not None:
                    grad = grad + control[name]
                p.add_(grad, alpha=-lr)


def flat(d, keys):
    return torch.cat([d[k].reshape(-1) for k in keys])


def unflat(t, reference, keys):
    return {
        k: x.view_as(reference[k]) for k, x in zip(keys, t.split([reference[k].numel() for k in keys]))
    }


def combine(states, weights, keys):
    return {k: sum(s[k] * float(a) for s, a in zip(states, weights)) for k in keys}


def robust(diff, name):
    """Coordinate rules, Krum with f=1 or geometric median. Rows are visible to the baseline."""
    n = len(diff)
    if name == "ARC-Trim":
        # ICLR 2025 ARC preprocessing, f=1. Only this plaintext comparator is clipped.
        norms = diff.norm(dim=1)
        cutoff = norms.sort(descending=True).values[2 * (n - 1) // n]
        diff = diff * (cutoff / norms.clamp_min(1e-12)).clamp(max=1)[:, None]
        name = "TrimmedMean"
    if name == "Median":
        return diff.median(dim=0).values
    if name == "TrimmedMean":
        return diff.sort(dim=0).values[1:-1].mean(0)
    if name in ("Krum", "Multi-Krum"):
        if n < 5:
            raise ValueError("Krum f=1 needs n>=5")
        distances = torch.cdist(diff, diff).square()
        distances.fill_diagonal_(float("inf"))
        scores = distances.sort(dim=1).values[:, : n - 3].sum(1)
        return diff[scores.argsort(stable=True)[: 1 if name == "Krum" else n - 3]].mean(0)
    z = diff.mean(0)
    for _ in range(20):
        w = (diff - z).norm(dim=1).clamp_min(1e-6).reciprocal()
        z = (w / w.sum()) @ diff
    return z


def fedawa(diff, start, w):
    # Eq. 3 in Shi et al., CVPR 2025. Optimize over the simplex using only a 5x5 Gram matrix.
    from scipy.optimize import minimize

    gram = (diff @ diff.T).double().cpu().numpy()
    b = (diff @ start).double().cpu().numpy()
    c = float(start @ start)
    costs = np.sqrt(np.maximum(np.diag(gram) - 2 * gram @ w + w @ gram @ w, 0))

    def score(p):
        return p @ costs + 1 - (c + p @ b) / math.sqrt(max(1e-24, c * (c + 2 * p @ b + p @ gram @ p)))

    return simplex(score, w, minimize)


def simplex(score, start, minimize):
    sol = minimize(
        score,
        start,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(start),
        constraints={"type": "eq", "fun": lambda p: p.sum() - 1},
        tol=1e-8,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.x / sol.x.sum()


def batches(data, i, step, args, seed, device, case):
    rng = np.random.default_rng([seed, step, i])
    n = len(data.train[i])
    result = []
    for _ in range(args.steps):
        idx = data.train[i][rng.choice(n, min(n, args.batch), replace=False)]
        x, y = data.batch(idx, device)
        if step > 1 and i + 1 == args.target and case == "label_shift":
            y = (y + 1) % data.classes
        result.append((x, y))
    return result


class Engine:
    def __init__(self, data, args, method, seed):
        self.data, self.args, self.method, self.seed = data, args, method, seed
        torch.manual_seed(seed + 2000)
        self.server = Model(data.shape, data.outputs, args.model).to(args.device)
        self.clients = [copy.deepcopy(self.server) for _ in ALL]
        self.aux = {}
        self.keys = list(dict(self.server.named_parameters()))
        self.bn = {
            p + "." + k
            for p, m in self.server.named_modules()
            if isinstance(m, nn.modules.batchnorm._BatchNorm)
            for k in m.state_dict()
        }
        self.signers = None
        if method == "pf-g1":
            from research.pf_g1.serial.pf_g1 import identities

            self.signers = identities()

    def state(self):
        return {
            "server": self.server.state_dict(),
            "clients": [m.state_dict() for m in self.clients],
            "aux": self.aux,
        }

    def restore(self, ck):
        self.server.load_state_dict(ck["server"])
        for m, s in zip(self.clients, ck["clients"], strict=True):
            m.load_state_dict(s)
        self.aux = ck["aux"]

    def advance(self, step, case):
        name = self.method
        data, args = self.data, self.args
        lr = args.lr
        server = self.server.state_dict()
        phase = (
            "staged"
            if name in HEAD + ("FedRep", "FedPAC")
            else ("base" if name == "FedBABU" else "joint")
        )
        sizes = data.weights
        w = sizes / sizes.sum()
        tasks = [batches(data, i, step, args, self.seed, args.device, case) for i in range(5)]
        if name in EXTRA:
            from .personal import personalized

            return personalized(self, tasks, step, case)
        candidates = []
        ctrls = []
        for i, m in enumerate(self.clients):
            control = None
            if name == "SCAFFOLD":
                old = self.aux.get(str(i), {})
                control = {k: self.aux.get("avg", {}).get(k, 0) - old.get(k, 0) for k in self.keys}
            if name in QUANT:
                m = copy.deepcopy(m)
            train_steps(m, tasks[i], lr, phase, server, 0.1 if name == "FedProx" else 0.0, control)
            state = m.state_dict()
            if name == "SCAFFOLD":
                ctrls.append(
                    {k: -control[k] + (server[k] - state[k]) / (lr * len(tasks[i])) for k in self.keys}
                )
            candidates.append(state)
        if ctrls:
            self.aux = {str(i): s for i, s in enumerate(ctrls)}
            self.aux["avg"] = combine(ctrls, [0.2] * 5, self.keys)
        if name == "Local":
            return {"status": "ok", "committed": 1, "upload_B": 0}
        if name in HEAD:
            key = "head.weight"
            head = server[key]
            delta = torch.stack([(m[key] - head).flatten() for m in candidates])
            if case == "within_flip" and step > 1:
                delta[args.target - 1].neg_()
            if name in QUANT:
                change, info = aggregate(
                    delta.cpu().double().numpy(),
                    sizes,
                    name,
                    case,
                    args.target,
                    step,
                    head.cpu().numpy(),
                    self.signers,
                    seed=self.seed,
                )
                if change is None:
                    return info
                for i in map(int, info["admitted"].split()):
                    self.clients[i - 1].load_state_dict(candidates[i - 1])
                change = torch.as_tensor(change, dtype=head.dtype, device=head.device)
                if name not in (*COMPONENTS, "pf-g1"):
                    info["upload_B"] = (
                        head.numel()
                        * 4
                        * (5 + (int(info["attempts"]) - 1) * len(info["admitted"].split()))
                    )
            else:
                attack = apply_float(delta, case, self.seed, step, args.target)
                change = torch.as_tensor(w, dtype=head.dtype, device=head.device) @ delta
                info = {"status": "ok", "committed": 1, "upload_B": head.numel() * 20, **attack}
            head.add_(change.view_as(head))
            for m in self.clients:
                m.load_state_dict({key: head}, strict=False)
            return info
        keys = [
            k
            for k in self.keys
            if not (name in ("FedRep", "FedPer", "FedBABU") and k.startswith("head."))
            and not (name == "FedBN" and k in self.bn)
        ]
        buffers = [
            k
            for k, v in server.items()
            if k not in self.keys and v.is_floating_point() and name != "FedBN"
        ]
        start = flat(server, keys)
        diffs = torch.stack([flat(m, keys) - start for m in candidates])
        if case == "within_flip" and step > 1:
            diffs[args.target - 1].neg_()
        attack = apply_float(diffs, case, self.seed, step, args.target)
        if name in ROBUST:
            change = robust(diffs, name)
        else:
            if name == "FedAWA":
                w = fedawa(diffs, start, self.aux.get("w", torch.tensor(w)).cpu().numpy())
                self.aux["w"] = torch.tensor(w)
            a = torch.as_tensor(w, device=start.device, dtype=start.dtype)
            if name == "FedNova":
                tau = torch.tensor([len(x) for x in tasks], device=start.device, dtype=start.dtype)
                change = (a @ tau) * ((a / tau) @ diffs)
            else:
                change = a @ diffs
            if name == "FedAdam":
                self.aux["m"] = 0.9 * self.aux.get("m", 0) + 0.1 * change
                self.aux["v"] = 0.99 * self.aux.get("v", 0) + 0.01 * change.square()
                change = 0.01 * self.aux["m"] / (self.aux["v"].sqrt() + 0.001)
        shared = {**unflat(start + change, server, keys), **combine(candidates, w, buffers)}
        if name == "FedLWS":
            # Eq. 8-9, beta=.1. Server step size 1, pseudo-gradients are model differences.
            local = dict(zip(keys, diffs.split([server[k].numel() for k in keys], dim=1)))
            for layer in dict.fromkeys(k.rsplit(".", 1)[0] for k in keys):
                group = [k for k in keys if k.rsplit(".", 1)[0] == layer]
                block = torch.cat([local[k] for k in group], dim=1)
                tau = (block - block.mean(0)).norm(dim=1).mean()
                prior = flat(server, group)
                norm = prior.norm()
                factor = norm / (norm + 0.1 * tau * (flat(shared, group) - prior).norm()).clamp_min(
                    1e-12
                )
                for k in group:
                    shared[k].mul_(factor)
        for m in [self.server, *self.clients]:
            m.load_state_dict(shared, strict=False)
        if name == "FedBABU" and step == args.rounds:
            for m, local in zip(self.clients, tasks):
                train_steps(m, local, lr, "head")
        return {
            "status": "ok",
            "committed": 1,
            **attack,
            "upload_B": 5
            * sum(t.numel() * t.element_size() for t in shared.values())
            * (2 if name == "SCAFFOLD" else 1),
        }
