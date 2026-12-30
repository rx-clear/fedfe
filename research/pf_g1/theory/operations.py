"""Functional count of NativeGroup.mul calls on honest joint block proofs."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from fedfe.crypto import block_proof as bp, native_proof
from research.pf_g1.parallel.pf_parallel import pairing_guard


def observe(d):
    # 32 and 33 exercise the backend's block boundary, not extra PF-G1 dimensions.
    public, key = bp.new_example(d, width=32, mode="joint")
    statement = native_proof.convert(public)
    values = [(-31, 0, 31)[k%3] for k in range(d)]
    group = native_proof.NativeGroup
    mul = group.mul
    count = 0

    def counted(point, scalar):
        nonlocal count
        count += 1
        return mul(point, scalar)

    with pairing_guard(), patch.object(group, "mul", staticmethod(counted)):
        ct, proof = bp.prove(statement, key, values)
        produced = count
        if not bp.verify(statement, ct, proof):
            raise ValueError("valid joint proof rejected")
        verified = count - produced
    b = (d+31)//32
    actual = (produced, verified, len(ct), len(proof))
    expected = (32*d+4*b+4, 38*d+6*b, 48*d, 928*d+96*b)
    if actual != expected:
        raise ValueError((d, actual, expected))
    return dict(dimension=d, blocks=b, prover_mul=produced, verifier_mul=verified,
                ciphertext_bytes=len(ct), proof_bytes=len(proof))


if __name__ == "__main__":
    print(json.dumps([observe(d) for d in (1,16,32,33,160)], indent=2))
