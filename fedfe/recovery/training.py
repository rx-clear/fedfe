"""Live TLS training on disjoint public shards, with a separate test oracle."""
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter_ns
import numpy as np

from fedfe.core import model
from fedfe.datasets import meddata
from fedfe.range_check.policy import (
    DEFAULT_SCALE, PROFILES, apply_personal, encode, encode_round, first_fit, select,
)
from fedfe.recovery.session import P, require, signed, valid


def pack(head):
    return head.astype(">f8").tobytes()


def head_hash(head):
    return sha256(pack(head)).hexdigest()


def reference_trace(sites, dataset, seed, rounds, *, encrypted=()):
    """Plaintext execution starting from the original weights, independent of session state."""
    require(len(encrypted) <= rounds, "Incomplete reference")
    head, private = meddata.binary_init(sites, dataset, seed)
    weights = [len(site[1]) for site in sites]
    trace = []
    for t in range(rounds + 1):
        if t:
            delta, proposed = model.local_updates(sites, head, private)
            batch = encode_round(delta, target=len(sites), proof=True)
            head, private, ok = apply_personal(head, private, proposed, weights, batch)
            require(ok.all(), "Plaintext reference unexpectedly rejected updates")
        scores = model.evaluate(sites, head, private)
        record = dict(round=t, model_hash=head_hash(head), **scores)
        if 0 < t <= len(encrypted):
            row = encrypted[t-1]
            require(row["before_model"] == trace[-1]["model_hash"] and
                    row["after_model"] == record["model_hash"] and
                    all(str(row[k]) == str(v) for k, v in batch.diagnostics().items()) and
                    all(abs(float(row[k]) - v) < 1e-12 for k, v in scores.items()),
                    f"Encrypted round {t} disagrees with replay")
        trace.append(record)
    return trace


@dataclass
class LocalTrainer:
    site: tuple
    private: tuple
    cases: tuple
    number: int = 0
    directory: str = 'full'

    def begin(self, channel, client, sk, pk, regid):
        # Each spawned process receives exactly one training shard and its own private state.
        message, signature = channel.recv()
        require(valid(pk[0], signature, "train", regid, *message), "Training request signature")
        sid, dataset, case, number, weights, data = message
        require(number == self.number + 1 and case == self.cases[self.number], "Training order")
        require(len(weights) == len(P.U) and weights[client-1] == len(self.site[1]), "Sample count")
        head = np.frombuffer(data, dtype=">f8").astype(np.float64).reshape(16, 1)
        require(np.isfinite(head).all(), "Invalid model")
        tick = perf_counter_ns()
        change, self.next_private = model.site_step(self.site, head, self.private)
        report = first_fit(change)
        duration = (perf_counter_ns() - tick).to_bytes(8, "big")
        channel.send([report, duration, signed(sk, "fit", regid, sid, client, report, duration)])
        profile, signature = channel.recv()
        require(valid(pk[0], signature, "profile", regid, sid, profile), "Profile signature")
        require(1 <= report <= profile <= len(PROFILES), "Incompatible profile")
        scale, limit = PROFILES[profile-1]
        self.encoded = encode(change, scale).tolist()
        require(limit == P.H == -P.L and all(P.L <= v <= P.H for v in self.encoded), "Range")
        self.context = sid, dataset, case
        self.number = number
        return dict(dim=head.size, scale=scale, model_hash=head_hash(head), w=weights)

    def freeze(self):
        # Every training round requires all uploads. An abort terminates the run.
        self.private = self.next_private


class TrainingRound:
    """Compute the public-data reference before timing, then commit only the decoded sum."""

    def __init__(self, dataset, case, number, sites, head, private, *, directory='full'):
        self.directory = directory
        self.dataset, self.case, self.number = dataset, case, number
        self.sites, self.head = sites, head
        self.weights = np.array([len(site[1]) for site in sites], dtype=np.int64)
        delta, self.candidates = model.local_updates(sites, head, private)
        self.batch = encode_round(delta, target=len(sites), proof=True)
        require(self.batch.accepted().all() and self.batch.clipped == 0, "Invalid clean updates")
        self.fixture = dict(dim=int(head.size), model_hash=head_hash(head), scale=self.batch.scale,
                            w=self.weights.tolist(), q=self.batch.values.tolist())
        self.committed = None

    def begin(self, channels, sid, sk, pk, regid, row):
        msg = (sid, self.dataset, self.case, self.number, self.fixture["w"], pack(self.head))
        sig = signed(sk, "train", regid, *msg)
        for i in P.U:
            channels[i].send([msg, sig])
        reports, costs = [], []
        for i in P.U:
            fit, duration, auth = channels[i].recv()
            require(valid(pk[i], auth, "fit", regid, sid, i, fit, duration), "Unsigned report")
            reports.append(fit)
            costs.append(int.from_bytes(duration, "big") / 1e6)
        require(all(type(x) is int and 1 <= x <= len(PROFILES) for x in reports), "No fit")
        # The proof bound is fixed. For smaller profiles only the scale is used.
        chosen = max(select(reports, len(P.U)), PROFILES.index((DEFAULT_SCALE, P.H)) + 1)
        require(tuple(reports) == self.batch.reports and chosen == self.batch.profile,
                "Local reports disagree with public reference")
        sig = signed(sk, "profile", regid, sid, chosen)
        for i in P.U:
            channels[i].send([chosen, sig])
        row.update(clients=len(P.U), client_train_max_ms=max(costs), **self.batch.diagnostics())

    def commit(self, aggregate, row):
        total = int(self.weights.sum())
        decoded = np.asarray(aggregate)
        require(decoded.dtype.kind in "iu", "Expected integer aggregate")
        reference = self.weights @ self.batch.values
        require(row["accepted_weight"] == total and np.array_equal(decoded, reference),
                "Public weighted sum mismatch")
        new = self.head + (decoded / (total * self.batch.scale)).reshape(self.head.shape)
        require(np.isfinite(new).all(), "Non-finite aggregate")
        row.update(before_model=head_hash(self.head), after_model=head_hash(new),
                   **model.evaluate(self.sites, new, self.candidates))
        self.committed = (new, self.candidates)
