"""Ordered server-side range-proof checks on already authenticated uploads."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing import get_context
from time import perf_counter


@dataclass(frozen=True)
class ProofResult:
    checked: tuple[int, ...]
    accepted: tuple[int, ...]
    seconds: float
    workers: int
    serial_seconds: float | None
    order: str

    def metrics(self):
        reference = self.serial_seconds
        return dict(
            verify_workers=self.workers,
            proof_checked_ids=" ".join(map(str, self.checked)),
            proof_accepted_ids=" ".join(map(str, self.accepted)),
            proof_verification_ms=self.seconds * 1000,
            proof_serial_ms=reference * 1000 if reference is not None else "",
            proof_speedup=reference / self.seconds if reference is not None and self.seconds else "",
            proof_order=self.order,
        )


class ProofVerifier:
    """Use identical statement, ciphertext and proof objects for both paths."""

    def __init__(self, verify, workers, pool):
        self.verify = verify
        self.workers = workers
        self.pool = pool

    def _run(self, jobs, pool):
        start = perf_counter()
        # Only public, server-built statements and the two byte strings enter the pool.
        # map preserves submission order and propagates worker failures to the caller.
        dispatch = map if pool is None else pool.map
        decisions = tuple(dispatch(self.verify, *zip(*jobs, strict=True))) if jobs else ()
        elapsed = perf_counter() - start
        if len(decisions) != len(jobs) or any(type(ok) is not bool for ok in decisions):
            raise RuntimeError("Missing or invalid proof verification result")
        return decisions, elapsed

    def check(self, jobs, *, compare=False, serial_first=False):
        jobs = tuple(jobs)
        clients = tuple(pub.client for pub, _, _ in jobs)
        if len(clients) != len(set(clients)):
            raise ValueError("Duplicate client in proof batch")
        if compare and self.pool is None:
            raise ValueError("Comparison requires at least two verification workers")
        order = "parallel" if self.pool is not None else "serial"
        reference_time = None
        if compare and serial_first:
            reference, reference_time = self._run(jobs, None)
            order = "serial,parallel"
        decisions, elapsed = self._run(jobs, self.pool)
        if compare and not serial_first:
            reference, reference_time = self._run(jobs, None)
            order = "parallel,serial"
        if compare and reference != decisions:
            raise RuntimeError("Serial and parallel proof verification disagree")
        accepted = tuple(i for i, ok in zip(clients, decisions, strict=True) if ok)
        return ProofResult(clients, accepted, elapsed, self.workers, reference_time, order)


def _load_external_backend():
    # A pinned flat checkout uses bare module names. Import it before unpickling jobs.
    from fedfe.sources import crypto_modules

    crypto_modules()


@contextmanager
def verification_pool(backend, workers=1):
    """One reusable pool per experiment. Serial execution starts no child processes."""
    if type(workers) is not int or not 1 <= workers <= 5:
        raise ValueError("Verification worker count must be between 1 and 5")
    if workers == 1:
        yield ProofVerifier(backend.verify, workers, None)
        return
    initializer = _load_external_backend if backend.__name__ == "block_proof" else None
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn"), initializer=initializer
    ) as pool:
        yield ProofVerifier(backend.verify, workers, pool)
