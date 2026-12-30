"""Separate persistent local lab workers, with one private proving process per simulated client.
The verifier pool is disjoint and only accepts the public statement and the submitted bytes.
The coordinator is a public-data test harness, not an isolation boundary.
"""
from contextlib import ExitStack
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import os
from time import perf_counter, process_time
from fedfe.crypto import block_proof as bp
from fedfe.crypto.native_proof import NativePublic, NativeGroup as G

MODES = ("serial","clients","server","both")


def portable(pub):
    """Only the coordinator's locally built statement, never an untrusted public key."""
    return (pub.mode, pub.d, pub.width, pub.system, pub.aid, pub.ready, pub.client,
            tuple(tuple(map(G.pt, row)) for row in pub.A), tuple(map(G.pt, pub.K)), G.pt(pub.J))


def native(data):
    mode, d, width, system, aid, ready, client, A, K, J = data
    return NativePublic(mode, d, width, system, aid, ready, client,
                        tuple(tuple(map(G.decode,row)) for row in A), tuple(map(G.decode,K)), G.decode(J))


def _ping():
    from pf_parallel import pairing_guard
    with pairing_guard():
        if G.decode(G.pt(G.generator)) != G.generator:
            raise ValueError("worker initialization")
    return os.getpid()


def _produce(public, value, row):
    from pf_parallel import pairing_guard
    start = process_time()
    with pairing_guard():
        output = bp.prove(native(public), value, row)
    return output, process_time()-start


def _admit(public, ciphertext, proof):
    from pf_parallel import pairing_guard
    start = process_time()
    with pairing_guard():
        accepted = bp.verify(native(public), ciphertext, proof)
    return accepted, process_time()-start


class Workers:
    """Use a fresh instance per local run, managed as a context. No network or shared cache."""
    def __init__(self, mode="both", verify_workers=5):
        if mode not in MODES or type(verify_workers) is not int or not 1 <= verify_workers <= 5:
            raise ValueError("invalid scheduling parameters")
        self.mode, self.verify_workers = mode, verify_workers
        self.stack = ExitStack()
        self.busy_s = 0
        self.active = False
        self.used = False

    def __enter__(self):
        if self.used:
            raise RuntimeError("create a new worker group")
        self.used = True
        t = perf_counter()
        try:
            def pool():
                return self.stack.enter_context(ProcessPoolExecutor(max_workers=1,mp_context=get_context("spawn")))
            self.clients = {i:pool() for i in range(1,6)} if self.mode in ("clients","both") else {}
            self.verifiers = [pool() for _ in range(self.verify_workers)] if self.mode in ("server","both") else []
            tasks = [p.submit(_ping) for p in (*self.clients.values(),*self.verifiers)]
            self.process_count = len(set(f.result(timeout=180) for f in tasks))
            if self.process_count != len(tasks):
                raise RuntimeError("workers should be distinct")
            self.startup_ms = (perf_counter()-t)*1000
            self.active = True
        except BaseException:
            self.stack.close()
            raise
        return self

    def __exit__(self,*args):
        self.active = False
        return self.stack.__exit__(*args)

    def _collect(self, jobs):
        results = {}
        for i, task in jobs.items():
            value, cost = task.result()
            results[i] = value
            self.busy_s += cost
        return results

    def prove(self, members, public, secrets, values):
        if not self.active or not self.clients:
            raise RuntimeError("unavailable proving workers")
        tasks = {i:self.clients[i].submit(_produce,portable(public[i]),secrets[i][0],values[i-1]) for i in members}
        return self._collect(tasks)

    def verify(self, members, public, submissions):
        if not self.active or not self.verifiers:
            raise RuntimeError("unavailable verification workers")
        # Caller has checked each signature already. Never pass private values.
        tasks = {i:self.verifiers[pos % len(self.verifiers)].submit(
                 _admit,portable(public[i]),submissions[i][0],submissions[i][1]) for pos,i in enumerate(members)}
        return self._collect(tasks)
