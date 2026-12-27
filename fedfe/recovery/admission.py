"""Schedule authenticated range checks without changing their inputs or freeze policy."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from socket import SHUT_RDWR
from statistics import mean, median
from time import perf_counter_ns as clock, process_time_ns

from fedfe.crypto.verification import ProofResult


def _receive(channel):
    packet, duration = channel.recv()
    arrived = clock()
    if type(duration) is not bytes or len(duration) != 8:
        raise ValueError("Invalid client timing")
    return packet, int.from_bytes(duration, "big") / 1e6, arrived


def _check(verify, statement, ciphertext, proof):
    # Runs in the existing public verification pool. No signing keys or client state.
    start = clock()
    cpu = process_time_ns()
    ok = verify(statement, ciphertext, proof)
    return ok, start, clock(), process_time_ns() - cpu


def active_ns(intervals, until=None):
    """Wall time with >=1 running proof task. Count concurrent intervals once."""
    end = total = 0
    for start, stop in sorted(intervals):
        if until is not None:
            stop = min(stop, until)
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def admit(channels, roster, verifier, prepare, mode, row):
    """Return only after every authenticated upload has passed verification.

    prepare(i, packet) checks the signature and key-share proof and constructs
    the public statement. Only then may the range job be sent to a worker.
    """
    roster = tuple(roster)
    if not roster or len(set(roster)) != len(roster) or mode not in ("batch", "pipeline"):
        raise ValueError("Invalid admission plan")
    if verifier.pool is None:
        raise ValueError("Timed admission requires a parallel verifier")
    started = clock()
    for i in roster:
        channels[i].send(["upload"])
    packages, futures, costs, arrivals = {}, {}, {}, {}
    first_dispatch = None

    def authenticate(i, received):
        packet, costs[i], arrivals[i] = received
        packages[i], job = prepare(i, packet)
        if job[0].client != i:
            raise ValueError("Proof identity differs from upload")
        return job

    def dispatch(i, job):
        nonlocal first_dispatch
        if first_dispatch is None:
            first_dispatch = clock()
        futures[i] = verifier.pool.submit(_check, verifier.verify, *job)

    try:
        if mode == "batch":
            received = {i: _receive(channels[i]) for i in roster}
            jobs = {i: authenticate(i, received[i]) for i in roster}
            for i in roster:
                dispatch(i, jobs[i])
        else:
            # Each TLS channel has exactly one reader; only the main thread
            # authenticates messages or interacts with the verifier.
            with ThreadPoolExecutor(max_workers=len(roster)) as readers:
                pending = {readers.submit(_receive, channels[i]): i for i in roster}
                try:
                    for done in as_completed(pending):
                        i = pending[done]
                        dispatch(i, authenticate(i, done.result()))
                except BaseException:
                    # Wake any remaining socket readers before joining the thread pool.
                    for future, i in pending.items():
                        if not future.done():
                            try:
                                channels[i].sock.shutdown(SHUT_RDWR)
                            except OSError:
                                pass
                    raise
        results = [futures[i].result() for i in roster]
        finished = clock()
        if any(ok is not True for ok, *_ in results):
            raise ValueError("Block proof validation")
    finally:
        for future in futures.values():
            future.cancel()
    last = max(arrivals.values())
    intervals = [(a, b) for _, a, b, _ in results]
    proof = ProofResult(roster, roster, (finished-first_dispatch)/1e9,
                        verifier.workers, None, "parallel")
    row.update(proof.metrics())
    row.update(admission=mode, upload_ms=(last-started)/1e6,
               client_crypto_mean_ms=mean(costs.values()), client_crypto_median_ms=median(costs.values()),
               client_crypto_max_ms=max(costs.values()),
               proof_active_ms=active_ns(intervals)/1e6,
               proof_cpu_ms=sum(cpu for *_, cpu in results)/1e6,
               proof_overlap_ms=active_ns(intervals, last)/1e6,
               dispatch_overlap_ms=max(0, last-first_dispatch)/1e6,
               early_checks=sum(a < last for a, _ in intervals))
    # Match client order even if sockets and verification jobs finished out of order.
    return {i: packages[i] for i in roster}, last
