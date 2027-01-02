"""Budget-matched adaptations. Prototype statistics use only sampled training batches."""

import copy

import torch
from torch.nn import functional as F

from .learner import combine, objective, simplex, train_steps


@torch.no_grad()
def prototypes(m, batches, classes):
    m.eval()
    # Compute label frequencies and feature moments on exactly the visited examples.
    z = torch.cat([m.base(x) for x, y in batches])
    y = torch.cat([y for x, y in batches])
    indicator = F.one_hot(y, classes).float()
    counts = indicator.sum(0)
    h = indicator.T @ z / len(z)
    variance = (z.square().sum(1).mean() - h.square().sum()).clamp_min(0) / len(z)
    means = h * len(z) / counts.clamp_min(1)[:, None]
    return means, counts, variance, h


def align_ala(model, server, weights, batches, first):
    # Adaptive local aggregation on head weights and bias. Lower layers use the server.
    model.base.load_state_dict(server.base.state_dict())
    anchor = {k: p.detach().clone() for k, p in model.head.named_parameters()}
    diff = {k: p.detach() - anchor[k] for k, p in server.head.named_parameters()}
    model.eval()

    def apply():
        with torch.no_grad():
            for k, p in model.head.named_parameters():
                p.copy_(anchor[k] + weights[k] * diff[k])

    apply()
    for j in range(10 if first else 1):
        x, y = batches[j % len(batches)]
        model.zero_grad(set_to_none=True)
        objective(model.head(model.base(x).detach()), y).backward()
        for k, p in model.head.named_parameters():
            weights[k].sub_(p.grad * diff[k]).clamp_(0, 1)
        apply()


def class_avg(m, tasks, lr, server):
    # Supervised contrastive loss, Gaussian second view, classifier proximity.
    m.train()
    for x, y in tasks:
        x2 = x + 0.02 * torch.randn_like(x)
        h = m.base(torch.cat([x, x2]))
        z = F.normalize(h, dim=1)
        scores = z @ z.T / 0.2
        labels = y.repeat(2)
        pos = labels[:, None].eq(labels)
        pos.fill_diagonal_(False)
        logp = scores.masked_fill(
            torch.eye(len(z), device=x.device, dtype=torch.bool), -1e9
        ).log_softmax(1)
        loss = objective(m.head(h), labels) - 0.1 * ((pos * logp).sum(1) / pos.sum(1)).mean()
        loss = loss + 0.05 * sum(
            (p - b.detach()).square().sum()
            for p, b in zip(m.head.parameters(), server.head.parameters())
        )
        m.zero_grad(set_to_none=True)
        loss.backward()
        with torch.no_grad():
            for p in m.parameters():
                p.add_(p.grad, alpha=-lr)


def personalized(e, tasks, step, case="clean"):
    method, clients, server = e.method, e.clients, e.server
    lr = e.args.lr
    w = e.data.weights / e.data.weights.sum()
    keys = list(server.state_dict())
    num = e.data.classes
    upload = 0
    attack = {}

    def send(state, mods):
        for m in mods:
            m.load_state_dict(state, strict=False)

    def mean(ms, targets, group):
        floating = [k for k in group if server.state_dict()[k].is_floating_point()]
        from .gaussian import GAUSSIAN, apply_float
        from .learner import flat, unflat

        payloads = [m.state_dict() for m in ms]
        if case in GAUSSIAN and step > 1:
            # Only the averaged parameter message is changed. Auxiliary statistics
            # and the client's private model are untouched.
            params = [k for k in floating if k in e.keys]
            start = flat(server.state_dict(), params)
            diffs = torch.stack([flat(d, params) - start for d in payloads])
            attack.update(apply_float(diffs, case, e.seed, step, e.args.target))
            for i in map(int, attack["attacked"].split()):
                payloads[i - 1].update(unflat(start + diffs[i - 1], server.state_dict(), params))
        mix = combine(payloads, w, floating)
        send(mix, targets)
        return 5 * sum(x.numel() * x.element_size() for x in mix.values())

    if method == "Ditto":
        start = server.state_dict()
        public = [copy.deepcopy(server) for m in clients]
        for public_i, private_i, local in zip(public, clients, tasks):
            train_steps(public_i, local, lr)
            train_steps(private_i, local, lr, anchor=start, mu=0.1)
        upload = mean(public, [server], keys)
    elif method == "FedALA":
        for i, (m, b) in enumerate(zip(clients, tasks)):
            if step > 1:
                weights = e.aux.setdefault(
                    str(i), {k: torch.ones_like(p) for k, p in m.head.named_parameters()}
                )
                align_ala(m, server, weights, b, step == 2)
            train_steps(m, b, lr)
        upload = mean(clients, [server], keys)
    elif method == "FedClassAvg":
        for i, (m, b) in enumerate(zip(clients, tasks)):
            torch.manual_seed(e.seed * 100000 + step * 5 + i)
            class_avg(m, b, lr, server)
        upload = mean(clients, [server, *clients], [k for k in keys if k.startswith("head.")])
    elif method == "FedGH":
        features = []
        labels = []
        for m, b in zip(clients, tasks):
            train_steps(m, b, lr)
            z, c, _, _ = prototypes(m, b, num)
            features.append(z[c > 0])
            labels.append(torch.nonzero(c > 0).flatten())
        x, y = torch.cat(features), torch.cat(labels)
        train_steps_head(server, x, y, lr)
        for m in clients:
            m.head.load_state_dict(server.head.state_dict())
        upload = x.numel() * 4 + y.numel() * 8
    elif method == "FedPAC":
        from scipy.optimize import minimize

        vs = []
        h = []
        means = []
        counts = []
        for m, b in zip(clients, tasks):
            _, _, v, t = prototypes(m, b, num)
            vs.append(v)
            h.append(t.flatten())
            train_steps(m, b, lr, "staged", proto=e.aux.get("proto"))
            means_i, c, _, _ = prototypes(m, b, num)
            means.append(means_i)
            counts.append(c)
        c = torch.stack(counts)
        e.aux["proto"] = (
            (torch.stack(means) * c[:, :, None]).sum(0) / c.sum(0).clamp_min(1)[:, None],
            c.sum(0) > 0,
        )
        upload = mean(clients, [server, *clients], [k for k in keys if k.startswith("base.")])
        heads = [copy.deepcopy(m.head.state_dict()) for m in clients]
        mat = torch.stack(h).double()
        for i, m in enumerate(clients):
            delta = mat - mat[i]
            q = (delta @ delta.T + torch.diag(torch.stack(vs))).cpu().numpy()
            a = simplex(lambda p, q=q: p @ q @ p, w, minimize)
            m.head.load_state_dict(combine(heads, a, heads[0].keys()))
        upload += 5 * 4 * (2 * num * 16 + num + 1 + sum(p.numel() for p in server.head.parameters()))
    else:
        raise ValueError(method)
    return {"status": "ok", "committed": 1, "upload_B": upload, **attack}


def train_steps_head(server, x, y, lr):
    server.head.zero_grad(set_to_none=True)
    objective(server.head(x), y).backward()
    with torch.no_grad():
        for p in server.head.parameters():
            p.add_(p.grad, alpha=-lr)
