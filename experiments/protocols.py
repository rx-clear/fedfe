"""Local, all-online integer-sum microbenchmarks. No transport or dropout recovery."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
from statistics import median
import struct
from time import perf_counter_ns

from fedfe.analysis.analyse import check
from fedfe.analysis.scaling import read_csv, write_csv
from fedfe.paths import CONFIGS, RESULTS

FIXTURES = CONFIGS / "fixtures.json"
ARCHIVE = RESULTS / "protocols"
MODES = ("NoEnc", "Masking-pairwise")
WORD = 2**32


def prepare(vectors, weights):
    """Build one public, sample-weighted input per client before the timed section."""
    columns = list(zip(*vectors, strict=True))
    check(columns and len(weights) == len(vectors) >= 2, "Missing clients or coordinates")
    check(all(type(w) is int and w > 0 for w in weights), "Invalid weight")
    check(all(sum(abs(w*q) for w, q in zip(weights, col)) < WORD//2 for col in columns),
          "Weighted sum may overflow signed int32")
    return [tuple(w*q for q in row) for w, row in zip(weights, vectors)]


def trial(inputs, mode):
    """Each endpoint independently derives its pair masks. Public keys are trusted in-process."""
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    check(mode in MODES, "Unknown mode")
    pack = struct.Struct(f"<{len(inputs[0])}I")
    masked = mode == MODES[1]
    start = perf_counter_ns()
    keys = [X25519PrivateKey.generate() for _ in inputs] if masked else []
    directory = [k.public_key().public_bytes_raw() for k in keys]
    ready = perf_counter_ns()
    uploads = []
    for i, row in enumerate(inputs):
        v = list(row)
        for j, public in enumerate(directory):
            if i == j:
                continue
            secret = keys[i].exchange(X25519PublicKey.from_public_bytes(public))
            stream = HKDF(algorithm=hashes.SHA256(), length=pack.size, salt=None,
                          info=b"fedfe/pairwise-sum/v1").derive(secret)
            sign = 1 if i < j else -1
            v = [a + sign*b for a, b in zip(v, pack.unpack(stream), strict=True)]
        uploads.append(pack.pack(*(x % WORD for x in v)))
    submitted = perf_counter_ns()
    sums = [sum(col) % WORD for col in zip(*(pack.unpack(msg) for msg in uploads), strict=True)]
    result = tuple(v if v < WORD//2 else v - WORD for v in sums)
    end = perf_counter_ns()
    # One key sent to the relay and forwarded to every other client.
    return result, dict(keygen_ns=ready-start if masked else 0, clients_ns=submitted-ready,
                        sum_ns=end-submitted, upload_B=sum(map(len, uploads)),
                        public_key_B=sum(map(len, directory))*len(inputs))


def fixtures():
    return json.loads(FIXTURES.read_text(encoding="utf-8"))


def run(out, repeat):
    import cryptography

    out.mkdir(parents=True)
    cfg = dict(repeat=repeat, clients=5, preflight_absent=[0, 1], warmup=1, python=platform.python_version(),
               cryptography=cryptography.__version__, fixture_sha256=sha256(FIXTURES.read_bytes()).hexdigest())
    rows = []
    for ds, fx in fixtures().items():
        for count in (5, 4):
            v = prepare(fx["q"][:count], fx["w"][:count])
            ref = tuple(map(sum, zip(*v, strict=True)))
            for i in range(repeat+1):
                for mode in (MODES if i % 2 else MODES[::-1]):
                    actual, costs = trial(v, mode)
                    check(actual == ref, f"Incorrect aggregation on {ds}")
                    if i:
                        rows.append(dict(dataset=ds, clients=count, mode=mode, repeat=i,
                                         **costs, sum_sha256=digest(actual)))
    write_csv(out / "samples.csv", rows)
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    write_csv(out / "summary.csv", summarize(out))


def digest(values):
    return sha256(struct.pack(f"<{len(values)}i", *values)).hexdigest()


def summarize(root):
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    check(cfg["fixture_sha256"] == sha256(FIXTURES.read_bytes()).hexdigest() and cfg["clients"] == 5
          and cfg["preflight_absent"] == [0, 1] and cfg["warmup"] == 1 and cfg["repeat"] > 0, "Invalid design")
    rows = read_csv(root / "samples.csv")
    raw = {(r["dataset"], int(r["clients"]), r["mode"], int(r["repeat"])): r for r in rows}
    fx = fixtures()
    check(len(raw) == len(rows) == len(fx)*2*len(MODES)*cfg["repeat"], "Missing or duplicated measurement")
    summary = []
    for ds, scenario in fx.items():
        for count in (5, 4):
            expected = digest([sum(scenario["w"][i] * scenario["q"][i][j] for i in range(count))
                               for j in range(scenario["dim"])])
            for mode in MODES:
                upload = count*scenario["dim"]*4
                keys = 0 if mode == "NoEnc" else 32*count*count
                times = []
                for i in range(1, cfg["repeat"]+1):
                    row = raw.get((ds, count, mode, i))
                    check(row and row["sum_sha256"] == expected, "Missing or incorrect sum")
                    check((int(row["upload_B"]), int(row["public_key_B"])) == (upload, keys), "Payload mismatch")
                    keygen, client, server = (int(row[k]) for k in ("keygen_ns", "clients_ns", "sum_ns"))
                    check((keygen == 0 if not keys else keygen > 0) and min(client, server) > 0, "Timing error")
                    times.append((keygen, client, server, keygen+client+server))
                med = [round(median(col)/1000, 4) for col in zip(*times, strict=True)]
                summary.append(dict(dataset=ds, clients=count, mode=mode, dim=scenario["dim"],
                                    repeats=len(times), keygen_us=med[0], clients_us=med[1], sum_us=med[2],
                                    total_us=med[3], upload_B=upload, public_key_B=keys))
    return summary


def audit(root=ARCHIVE):
    rows = summarize(root)
    check(read_csv(root / "summary.csv") == [{k: str(v) for k, v in r.items()} for r in rows],
          "Summary differs from samples")
    return dict(status="PASS", groups=len(rows), trials=sum(r["repeats"] for r in rows),
                checked_coordinates=sum(r["repeats"]*r["dim"] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="New directory for a live run")
    action.add_argument("--check", type=Path, nargs="?", const=ARCHIVE, help="Verify archived or custom samples")
    parser.add_argument("--repeat", type=int, default=30)
    args = parser.parse_args()
    if args.out:
        if args.repeat < 1 or args.out.exists():
            parser.error("Choose a positive repeat count and a new output directory")
        run(args.out, args.repeat)
    print(json.dumps(audit(args.out or args.check), indent=2))
