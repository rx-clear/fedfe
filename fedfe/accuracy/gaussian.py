"""Deterministic public-data Gaussian client faults, independent of the training RNG."""

import hashlib

import numpy as np

# In model-weight units, calibrated to the existing maximum quantization scale.
SIGMA = 16 / 512
STRENGTH = {
    "gauss_low": 4 / 512,
    "gauss": SIGMA,
    "gauss_high": 64 / 512,
    "gauss_add": SIGMA,
    "gauss_bound": SIGMA,
    "gauss_fit": SIGMA,
    "gauss_two": SIGMA,
}
COMBINED = {
    "gauss_proof": "invalid_proof",
    "gauss_share": "bad_share",
    "gauss_reply": "bad_reply",
    "gauss_dropout": "dropout",
    "gauss_key": "bad_key",
}
GAUSSIAN = (*STRENGTH, *COMBINED)


def attackers(case, target):
    if case == "gauss_two":
        return tuple(sorted((target, 4 if target == 5 else 5)))
    return (target,)


def draw(case, seed, step, site, dim):
    """Share a normal tape across policies and strengths. No dependence on honest labels."""
    rng = np.random.default_rng([0x47415553, int(seed), int(step), int(site)])
    x = rng.standard_normal(dim) * STRENGTH.get(case, SIGMA)
    if case == "gauss_bound" or case in COMBINED:
        # Independent coordinate-wise rejection sampling. No point mass at either limit.
        mask = np.abs(x) > 31 / 512
        while mask.any():
            x[mask] = rng.standard_normal(int(mask.sum())) * SIGMA
            mask = np.abs(x) > 31 / 512
    return x


def disturb(matrix, case, seed, step, target):
    """Change only outbound messages. Returns changed deltas and a reproducible audit trail."""
    if case not in GAUSSIAN or step == 1:
        return matrix, {}
    out = matrix.copy()
    party = attackers(case, target)
    h = hashlib.sha256()
    for site in party:
        x = draw(case, seed, step, site, out.shape[1])
        h.update(x.astype(">f8").tobytes())
        if case == "gauss_add":
            out[site - 1] += x
        else:
            out[site - 1] = x
    return out, {
        "attacked": " ".join(map(str, party)),
        "sigma": STRENGTH.get(case, SIGMA),
        "attack_dim": out.shape[1],
        "noise_sha256": h.hexdigest(),
    }


def apply_float(tensor, case, seed, step, target):
    if case not in GAUSSIAN or step == 1:
        return {}
    import torch

    sites = attackers(case, target)
    h = hashlib.sha256()
    for site in sites:
        x = draw(case, seed, step, site, tensor.shape[1])
        h.update(x.astype(">f8").tobytes())
        v = torch.as_tensor(x, dtype=tensor.dtype, device=tensor.device)
        if case == "gauss_add":
            tensor[site - 1].add_(v)
        else:
            tensor[site - 1].copy_(v)
    return {
        "attacked": " ".join(map(str, sites)),
        "sigma": STRENGTH.get(case, SIGMA),
        "attack_dim": tensor.shape[1],
        "noise_sha256": h.hexdigest(),
    }
