"""Replay the repository's crypto components on the actual head update in every round."""

from functools import lru_cache
from hashlib import sha256
from time import perf_counter

import numpy as np

COMPONENTS = (
    "SecAgg-honest",
    "RiseFL-L2",
    "GoFE-DMCFE",
    "Masking",
    "BatchCrypt-packed",
    "Lepcat-packed",
    "DCR-MCFE-reference",
    "PF-FedFE",
    "FedFE-pairing",
)


@lru_cache(1)
def params():
    from fedfe.crypto.sum_bench import parameters

    return parameters()


@lru_cache(1)
def pairing():
    from experiments import matched
    from fedfe.crypto import protocol

    system, matched._GT = protocol.setup_system()
    matched._REGISTRATION = protocol.register_clients(system)
    return matched


def forward(name, q, w, head, step, scale):
    from experiments.protocols import prepare
    from fedfe.crypto import sum_bench

    ws = w.tolist()
    rows = prepare(q.tolist(), ws)
    detail = {}
    setup = None
    if name == "FedFE-pairing":
        interface = pairing()
    elif name == "BatchCrypt-packed":
        setup = (None, batch_keys())
    elif name not in ("SecAgg-honest", "Masking", "GoFE-DMCFE", "RiseFL-L2"):
        setup = params()
    start = perf_counter()
    if name == "SecAgg-honest":
        from .secagg import sum_honest

        z, size = sum_honest(rows)
    elif name == "RiseFL-L2":
        from .rise import sum_l2

        z, size = sum_l2(rows, max(ws))
    elif name == "GoFE-DMCFE":
        import json
        import os
        import subprocess

        from fedfe.paths import ROOT

        exe = ROOT / "runs" / ("gofe.exe" if os.name == "nt" else "gofe")
        call = subprocess.run(
            [str(exe)],
            input=json.dumps({"Q": q.tolist(), "W": ws}),
            text=True,
            capture_output=True,
            check=True,
            timeout=900,
        )
        result = json.loads(call.stdout)
        z, size = result["Z"], result["Bytes"]
    elif name == "PF-FedFE":
        from fedfe.crypto import pf_fedfe

        z, c = pf_fedfe.aggregate(
            q.tolist(),
            ws,
            setup[0],
            model=sha256(head.tobytes()).hexdigest(),
            step=step,
            scale=scale,
            case="online",
            rotation=0,
        )
        size = c["vector_B"]
    elif name == "FedFE-pairing":
        z, size, stat = interface.fedfe_trial(
            {"dim": q.shape[1], "w": ws, "q": q.tolist(), "scale": scale}
        )
        detail.update(
            verify_ms=stat["verification_ms"],
            key_rows=stat["key_checks"],
            proof_ms=stat["generation_ms"],
        )
        size += stat["proof_B"]
    else:
        z, size = sum_bench.aggregate(name, rows, ws, setup)
    detail.update(crypto_ms=1000 * (perf_counter() - start), crypto_payload_B=size)
    if not np.array_equal(z, w @ q):
        raise RuntimeError("Component mismatch " + name)
    return np.asarray(z), detail


@lru_cache(1)
def batch_keys():
    from phe.paillier import generate_paillier_keypair

    return generate_paillier_keypair(n_length=2048)
