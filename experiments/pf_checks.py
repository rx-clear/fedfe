"""Run the pinned serial PF-G1 simulator with its existing public test fixtures."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import csv
from importlib.metadata import version
import json
from multiprocessing import get_context
from pathlib import Path
import platform
from unittest.mock import patch

from fedfe.paths import ROOT, RUNS
from research.pf_g1.validation.cases import CLIENTS, FIXTURES, cases, digest, ids

SIGNERS = None


def setup():
    global SIGNERS
    from research.pf_g1.serial import pf_g1 as protocol
    SIGNERS = protocol.identities()


@contextmanager
def observe(p):
    """Delegate every call unchanged. Record only event names, never arguments or keys."""
    events = []
    original_take = p.LocalGate.take
    original_interpolate = p.p.interpolate
    original_check = p.check_key
    original_decoder = p.p.make_table

    def take(*args, **kwargs):
        result = original_take(*args, **kwargs)
        events.append('grant')
        return result

    def interpolate(*args, **kwargs):
        events.append('interpolate')
        return original_interpolate(*args, **kwargs)

    def check(*args, **kwargs):
        events.append('check')
        result = original_check(*args, **kwargs)
        events.append('passed')
        return result

    def decoder(*args, **kwargs):
        events.append('decoder')
        return original_decoder(*args, **kwargs)

    with patch.object(p.LocalGate, 'take', take), patch.object(p.p, 'interpolate', interpolate), \
            patch.object(p, 'check_key', check), patch.object(p.p, 'make_table', decoder):
        yield events


def execute(case):
    from research.pf_g1.serial import pf_g1 as p
    from fedfe.range_check.review import ScaleReview
    review = None
    if case.family == 'review':
        review = ScaleReview(tuple(2 if i in case.excluded else 1 for i in CLIENTS))
    rows = []
    for attempt in ((1, 2) if review else (1,)):
        fx = case.fixture(attempt)
        excluded = case.excluded if attempt == 1 else case.second
        options = dict(live=case.live, bad_response=case.bad_reply, delay=case.delayed,
                       bad_delayed=case.bad_repair, corrupt_key=case.family == 'key', review=review)
        options['bad_share' if case.family == 'share' else 'invalid'] = excluded
        with p.pairing_guard(), observe(p) as events:
            try:
                value, stats = p.run(fx, SIGNERS, **options)
            except ValueError as exc:
                if case.family != 'key' or str(exc) != 'aggregate key mismatch':
                    raise
                # This exception returns no session ID or counters. Never fill them in.
                value, stats = None, dict(outcome='key_rejected')
        fields = ('session', 'admitted', 'mass', 'sent', 'valid', 'key_rows', 'resends', 'outcome')
        rows.append(dict(case=case.name, attempt=attempt, scale=fx['scale'],
                         **{k: stats.get(k, '') for k in fields},
                         events=' '.join(events), review=review.state if review else '',
                         output=ids(value) if value is not None else ''))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=RUNS / 'pf-checks')
    parser.add_argument('--workers', type=int, default=2)
    a = parser.parse_args()
    if a.workers < 1:
        parser.error('Use at least one worker')
    libraries = {k: version(k) for k in ('pyblst', 'cryptography', 'py-ecc', 'numpy')}
    jobs = list(cases())
    a.out.mkdir(parents=True, exist_ok=False)
    files = ['research/pf_g1/serial/pf_g1.py', 'fedfe/crypto/protocol.py',
             'fedfe/crypto/block_proof.py', 'fedfe/crypto/native_proof.py',
             'fedfe/range_check/review.py', 'research/pf_g1/validation/cases.py',
             'experiments/pf_checks.py', FIXTURES.relative_to(ROOT).as_posix()]
    meta = dict(schema=1, workers=a.workers, python=platform.python_version(), packages=libraries,
                sha256={k: digest(ROOT / k) for k in files})
    path = a.out / 'attempts.csv'
    with ProcessPoolExecutor(a.workers, mp_context=get_context('spawn'), initializer=setup) as pool, \
            path.open('x', newline='', encoding='utf-8') as out:
        for n, records in enumerate(pool.map(execute, jobs), 1):
            if n == 1:
                writer = csv.DictWriter(out, fieldnames=list(records[0]), lineterminator='\n')
                writer.writeheader()
            writer.writerows(records)
            if n % 50 == 0 or n == len(jobs):
                out.flush()
                print(n, '/', len(jobs), records[-1]['case'], flush=True)
    meta['records_sha256'] = digest(path)
    (a.out / 'metadata.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    print('Recorded', len(jobs), 'cases. Verify with python -m fedfe audit-pf-checks --run', a.out)


if __name__ == '__main__':
    main()
