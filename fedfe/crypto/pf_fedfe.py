"""PF-FedFE feasibility study on public vectors, not a production FE construction.

The research harness trusts the local quantizer. Signatures authenticate the frozen
messages. They do not prove their ranges, weights or key-share consistency.
"""
from hashlib import sha256
import json
import struct
from time import perf_counter_ns

from fedfe.analysis.analyse import check
from fedfe.crypto import sum_bench as kernel

CASES = {"online": 0, "off1": 1, "off2": 2, "repair": 2, "stop": 3}
CLIENTS = 5
BOUND = 31
THRESHOLD = kernel.THRESHOLD


def responders(case, rotation):
    """Rotate responders in the five-member frozen roster. Transport simulations use 0-based IDs."""
    check(case in CASES and type(rotation) is int and rotation >= 0, "Invalid schedule")
    return tuple(sorted((rotation+i) % CLIENTS for i in range(CLIENTS-CASES[case])))


def context_digest(model, step, weights, scale, dimension, n):
    check(len(model) == 64 and all(c in "0123456789abcdef" for c in model), "Model digest")
    check(type(step) is int and step > 0 and type(scale) is int and scale in (512, 256, 128, 64),
          "Invalid step or scale")
    info = ["PF-FedFE/lab/v1", model, step, list(enumerate(weights, 1)), scale, BOUND, dimension,
            THRESHOLD, sha256(n.to_bytes(256, "big")).hexdigest()]
    return sha256(json.dumps(info, separators=(",", ":")).encode()).digest()


def checked_rows(q, weights):
    check(len(q) == len(weights) == CLIENTS, "Five submissions required")
    check(all(type(w) is int and 0 < w < 2**31 for w in weights) and
          sum(weights)*BOUND < 2**31, "Invalid weights")
    check(len(q[0]) in (16, 160) and all(len(row) == len(q[0]) for row in q), "Invalid dimensions")
    check(all(type(x) is int and abs(x) <= BOUND for row in q for x in row),
          "Local input outside [-31,31]")
    return [tuple(w*x for x in row) for row, w in zip(q, weights, strict=True)]


class FrozenRelease:
    """One in-memory run. Issue responses from live clients only after agreement.

    The simulator has access to all roles. Recovery reconstructs only the personal
    mask seed of an already accepted client, never a signing or encryption key.
    """
    def __init__(self, context, live, repair):
        check(len(context) == 32 and all(type(i) is int and 0 <= i < CLIENTS for i in live)
              and len(set(live)) == len(live), "Invalid recovery participants")
        check(not repair or len(live) == THRESHOLD, "Repair schedule")
        self.context, self.live, self.repair = context, tuple(live), repair
        self.used = False
        self.returned = self.recovered = self.resends = self.response_bytes = 0
        self.recovery_ns = 0
        self.tag = None

    def _freeze(self, group, encrypted, parts):
        check(len(encrypted) == len(parts) == len(group.ids) == CLIENTS, "Incomplete roster")
        self.tag = sha256(group.tag+self.context).digest()
        leaves = []
        for i, values, part in zip(group.ids, encrypted, parts, strict=True):
            payload = (self.tag+bytes([i])+struct.pack(">I", len(values))
                       +b"".join(v.to_bytes(512, "big") for v in values)
                       +part.to_bytes(662, "big", signed=True))
            signature = group.signers[i].sign(payload)
            group.signers[i].public_key().verify(signature, payload)
            leaves.append(sha256(payload+signature).digest())
        frozen = sha256(b"PF/freeze"+self.tag+b"".join(leaves)).digest()
        group.agree(frozen)
        return frozen

    def _packets(self, group, missing):
        # Only these recipient caches may be read after the freeze. Withhold one
        # first delivery in repair mode, then forward the identical sealed packet.
        needed = [(i, j) for i in missing for j in self.live]
        delayed = needed[0] if self.repair else None
        cache = {k: group.packets[k] for k in needed if k != delayed}
        if delayed is not None:
            cache[delayed] = group.packets[delayed]
            self.resends += 1
        return cache

    def collect(self, group, encrypted, parts):
        check(not self.used, "Release already attempted")
        self.used = True
        frozen = self._freeze(group, encrypted, parts)
        # After freeze, neither signatures nor responses from offline clients are used.
        if len(self.live) < THRESHOLD:
            return None
        tick = perf_counter_ns()
        missing = [i for i in group.ids if i not in self.live]
        cache = self._packets(group, missing)
        shares = {i: [] for i in missing}
        seeds = {}
        for j in self.live:
            received = {}
            for i in missing:
                aad = group.tag+bytes([i, j])
                packet = group.inbox[j, i].decrypt(bytes(12), cache[i, j], aad)
                index = 1+j-int(j > i)
                check(len(packet) == 33 and packet[0] == index, "Share index or size")
                received[i] = packet
            reply = (b"PF/response"+frozen+bytes(self.live)+bytes([j])+group.noise[j]
                     +b"".join(bytes([i])+received[i] for i in missing))
            signature = group.signers[j].sign(reply)
            group.signers[j].public_key().verify(signature, reply)
            self.returned += 1
            self.response_bytes += len(reply)+len(signature)
            seeds[j] = group.noise[j]
            for i, packet in received.items():
                shares[i].append((packet[0], packet[1:]))
        for i, pieces in shares.items():
            check(len(set(idx for idx, _ in pieces)) == len(pieces) >= THRESHOLD, "Missing distinct shares")
            seeds[i] = kernel.combine(pieces)
            self.recovered += 1
        self.recovery_ns = perf_counter_ns()-tick
        return [seeds[i] for i in group.ids]


def aggregate(q, weights, n, *, model, step, scale, case, rotation):
    """Run the packed DCR component on locally checked public quantized rows."""
    check(type(n) is int and n.bit_length() == 2048, "Expected benchmark modulus")
    rows = checked_rows(q, weights)
    context = context_digest(model, step, weights, scale, len(q[0]), n)
    gate = FrozenRelease(context, responders(case, rotation), case == "repair")
    values, size = kernel.dcr(rows, weights, n, decentralized=True, release=gate)
    check(gate.used and (values is not None) == (len(gate.live) >= THRESHOLD), "Release outcome")
    return values, dict(tag=gate.tag.hex(), live=" ".join(str(i+1) for i in gate.live),
                        responses=gate.returned, recovered_seeds=gate.recovered, resends=gate.resends,
                        response_B=gate.response_bytes, recovery_ns=gate.recovery_ns, vector_B=size)
