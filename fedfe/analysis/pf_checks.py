"""Check the PF-G1 conformance traces against a plaintext specification and enumerate ScaleReview."""
import argparse
from collections import Counter
import csv
from itertools import product
import json
from pathlib import Path

from fedfe.paths import ROOT
from fedfe.range_check.review import ScaleReview
from research.pf_g1.validation.cases import HERE, CLIENTS, cases, digest, ids, subsets

ARCHIVE = HERE / 'results'
SCALES = {1: 512, 2: 256, 3: 128, 4: 64}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def must_reject(operation, *args):
    try:
        operation(*args)
    except ValueError:
        return
    raise ValueError('Expected a closed or inconsistent review to be rejected')


def review_states():
    """All rank vectors including NO_FIT, ordered subsets and possible second admissions."""
    counts = Counter()
    for reports in product(range(1, 6), repeat=5):
        counts['report_vectors'] += 1
        members = tuple(i for i in CLIENTS if reports[i-1] != 5)
        if len(members) < 4:
            must_reject(ScaleReview, reports)
            counts['preflight_stop'] += 1
            continue
        first = min(SCALES[reports[i-1]] for i in members)
        for admitted in subsets(members):
            best = min((SCALES[reports[i-1]] for i in admitted), default=0)
            outcome = ('abort' if len(admitted) < 4 else
                       'retry' if best > first else 'release')
            counts['first_' + outcome] += 1
            for final in (subsets(admitted) if outcome == 'retry' else (None,)):
                coordinator = ScaleReview(reports)
                require(coordinator.begin('round', first) == (1, members, b''), 'Initial roster')
                require(coordinator.decide(admitted, b'public') == outcome, 'Initial decision')
                if final is not None:
                    must_reject(coordinator.begin, 'changed', best)
                    require(coordinator.begin('round', best) == (2, admitted, b'public'), 'Retry context')
                    action = 'release' if final == admitted else 'abort'
                    require(coordinator.decide(final) == action, 'Second decision')
                    counts['second_' + action] += 1
                if coordinator.state == 'release':
                    require(coordinator.scale == best and coordinator.members == admitted,
                            'Final roster or scale')
                must_reject(coordinator.begin, 'round', coordinator.scale)
                counts['terminal_paths'] += 1
    return dict(counts)


def expected(case, n):
    """Reference policy over public sets. Does not invoke any crypto backend."""
    fx = case.fixture(n)
    retry = case.family == 'review'
    accepted = sorted(set(CLIENTS) - set(case.excluded) - (set(case.second) if n == 2 else set()))
    online = set(accepted).intersection(case.live)
    good = online.difference(case.bad_reply)
    weight = sum(fx['w'][i-1] for i in accepted)
    if retry and n == 1:
        outcome = 'retry'
    elif retry and case.second:
        outcome = 'abort'
    elif len(accepted) < 4:
        outcome = 'admission_stop'
    elif len(online) < 3:
        outcome = 'threshold_stop'
    elif case.bad_repair:
        outcome = 'repair_stop'
    elif len(good) < 3:
        outcome = 'response_stop'
    elif case.family == 'key':
        outcome = 'key_rejected'
    else:
        outcome = 'ok'
    sent = len(online) if outcome in ('response_stop', 'ok', 'key_rejected') else 0
    trace = ['grant'] * sent
    if outcome in ('ok', 'key_rejected'):
        trace += ['interpolate', 'check']
    output = ''
    if outcome == 'ok':
        trace += ['passed', 'decoder']
        output = ids(sum(fx['w'][i-1]*col[i-1] for i in accepted)
                     for col in zip(*fx['q'], strict=True))
    row = dict(case=case.name, attempt=n, scale=fx['scale'], admitted=ids(accepted), mass=weight,
               sent=sent, valid=len(good) if sent else 0, key_rows=2 if outcome == 'ok' else 0,
               resends=int(case.delayed), outcome=outcome, events=' '.join(trace),
               review=('release' if outcome == 'ok' else outcome) if retry else '', output=output)
    if outcome == 'key_rejected':
        # No returned stats on a key-check exception. Only the events are observable.
        for k in ('admitted', 'mass', 'sent', 'valid', 'key_rows', 'resends'):
            row[k] = ''
    return {k: str(v) for k, v in row.items()}


def check_rows(rows):
    rows = iter(rows)
    seen, names, by_family = set(), set(), {}
    outcomes, totals = Counter(), Counter()
    for case in cases():
        require(case.name not in names, 'Duplicate plan entry')
        names.add(case.name)
        group = by_family.setdefault(case.family, Counter())
        group['cases'] += 1
        outputs = 0
        for n in ((1, 2) if case.family == 'review' else (1,)):
            row = next(rows, None)
            require(row is not None, 'Missing case ' + case.name)
            ref = expected(case, n)
            require(set(row) == set(ref) | {'session'}, 'Unexpected columns')
            for k, v in ref.items():
                require(row[k] == v, f'{case.name} attempt {n}: {k} disagrees with specification')
            session = row['session']
            status = row['outcome']
            if status == 'key_rejected':
                require(session == '', 'Unexpected ID on exception')
            else:
                require(len(session) == 64 and all(c in '0123456789abcdef' for c in session)
                        and session not in seen, 'Missing or reused session ID')
                seen.add(session)
            outcomes[status] += 1
            group['attempts'] += 1
            if row['output']:
                outputs += 1
                group['outputs'] += 1
                totals['checked_coordinates'] += len(row['output'].split())
            else:
                totals['no_decoder'] += 1
                if 'grant' in row['events']:
                    totals['no_output_after_grants'] += 1
        require(outputs <= 1, 'Multiple outputs in one review')
        group['stopped'] += 1 - outputs
    require(next(rows, None) is None, 'Unexpected extra attempts')
    require(len(names) == 1352 and sum(outcomes.values()) == 1377, 'Incomplete plan')
    return dict(cases=len(names), attempts=sum(outcomes.values()), returned_session_ids=len(seen),
                outputs=outcomes['ok'], stopped_cases=len(names)-outcomes['ok'],
                outcomes=dict(outcomes), by_family={k: dict(v) for k, v in by_family.items()}, **totals)


def audit(folder):
    meta = json.loads((folder / 'metadata.json').read_text(encoding='utf-8'))
    sources = {'research/pf_g1/serial/pf_g1.py', 'fedfe/crypto/protocol.py',
               'fedfe/crypto/block_proof.py', 'fedfe/crypto/native_proof.py',
               'fedfe/range_check/review.py', 'research/pf_g1/validation/cases.py',
               'experiments/pf_checks.py', 'configs/fixtures.json'}
    require(meta['schema'] == 1 and set(meta['sha256']) == sources, 'Manifest mismatch')
    for name in sources:
        require(meta['sha256'][name] == digest(ROOT / name), 'Changed source or fixture: ' + name)
    path = folder / 'attempts.csv'
    require(meta['records_sha256'] == digest(path), 'Unexpected records digest')
    with path.open(encoding='utf-8', newline='') as stream:
        result = check_rows(csv.DictReader(stream))
    result['review_state_check'] = review_states()
    return result


def compare_runs(first, second):
    """Compare observable traces across runs. Three key errors return no IDs."""
    used = set()
    count = 0
    with (first / 'attempts.csv').open(encoding='utf-8', newline='') as one, \
            (second / 'attempts.csv').open(encoding='utf-8', newline='') as two:
        for a, b in zip(csv.DictReader(one), csv.DictReader(two), strict=True):
            for row in (a, b):
                session = row.pop('session')
                if session:
                    require(session not in used, 'Session ID reused across runs')
                    used.add(session)
            require(a == b, 'Runs disagree: ' + a['case'])
            count += 1
    return count, len(used)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, help='Audit a new run instead of the repository archive')
    parser.add_argument('--repeat', type=Path, help='Second run for checking reproducibility')
    parser.add_argument('--export', type=Path, help='Write the verified summary to a new JSON file')
    args = parser.parse_args()
    report = audit(args.run or ARCHIVE)
    if not args.run:
        prior = json.loads((ARCHIVE / 'summary.json').read_text(encoding='utf-8'))
        require(prior == report, 'Archive summary mismatch')
    repeat = args.repeat or (None if args.run else HERE / 'repeat')
    if repeat:
        require(audit(repeat) == report, 'Different summary on repeat')
        count, sessions = compare_runs(args.run or ARCHIVE, repeat)
        print(f'PASS | {count} matched attempt records, {sessions} distinct returned IDs')
    raw = json.dumps(report, indent=2, sort_keys=True)
    if args.export:
        with args.export.open('x', encoding='utf-8') as f:
            f.write(raw + '\n')
    print(raw)
    print('PASS | release rules, integer outputs and finite review states')


if __name__ == '__main__':
    main()
