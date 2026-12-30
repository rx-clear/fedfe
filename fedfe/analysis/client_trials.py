"""Verify client assignments, admissions and paired summaries without downloading images."""
import argparse
import csv
import gzip
from itertools import product
import json
from math import isclose
from pathlib import Path

from experiments.client_trials import ALL, CASES, DATASETS, summarize, text
from fedfe.analysis.audit_base import check
from fedfe.paths import CONFIGS, ROOT

ARCHIVE = ROOT / 'research/pf_g1/client_trials'


def read(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def indexed(rows, *fields):
    result = {tuple(row[k] for k in fields): row for row in rows}
    check(len(rows) == len(result), 'Duplicate entry')
    return result


def verify_attempts(proofs, case, step, dimension, sessions):
    accepted = step['accepted_ids']
    for n in range(1, int(step['retry']) + 2):
        r = proofs.pop((step['dataset'], case, str(n)))
        outcome = 'retry' if n == 1 and step['retry'] == '1' else (
            'abort' if step['committed'] == '0' else 'ok')
        released = outcome == 'ok'
        check(r['outcome'] == outcome and r['admitted'] == accepted and r['step'] == '2'
              and r['seed'] == step['seed'] and r['client'] == step['client']
              and r['invalid_proof_ids'] == (step['overflow_ids'] if n == 1 else '')
              and r['members'] == (text(ALL) if n == 1 else accepted)
              and r['scale'] == step['scale_before' if n == 1 else 'scale_final'], 'Proof decision')
        check(int(r['matched_coordinates']) == (dimension if released else 0)
              and int(r['sent']) == (len(accepted.split()) if released else 0)
              and int(r['key_rows']) == (2 if released else 0), 'Proof release')
        check(len(r['session']) == 64 and r['session'] not in sessions, 'Session reuse')
        sessions.add(r['session'])


def audit(folder):
    cfg = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
    sources = json.loads((CONFIGS / 'sources.json').read_text(encoding='utf-8'))
    check((folder/'FINISHED.txt').is_file() and tuple(cfg['cases']) == CASES and
          cfg['clients'] == 5 and cfg['alpha'] == .5 and cfg['minimum'] == 4 and
          cfg['attack_start'] == 2 and cfg['rounds'] >= 2 and cfg['limit'] == 31 and
          not cfg['clipping'] and not cfg['direction_verification'], 'Trial configuration')
    client = cfg['client']
    check(client in ALL and set(cfg['datasets']) <= set(DATASETS), 'Unexpected study')
    peers = tuple(i for i in ALL if i != client)
    seeds = list(map(str, cfg['seeds']))
    sites = indexed(read(folder/'sites.csv'), 'dataset', 'seed', 'client')
    runs = indexed(read(folder/'runs.csv'), 'dataset', 'seed', 'case')
    trace = folder/'rounds.csv'
    logs = indexed(read(trace if trace.exists() else folder/'rounds.csv.gz'),
                   'dataset', 'seed', 'case', 'step')
    proofs = indexed(read(folder/'pf_checks.csv'), 'dataset', 'case', 'attempt') if cfg['pf_check'] else {}
    sessions, verified = set(), []
    for ds, seed in product(cfg['datasets'], seeds):
        source = sources[ds]
        split = 'test' if 'files' in source else 'validation'
        checksum = source['files'][0]['sha256'] if split == 'test' else source['sha256']
        check(cfg['input_sha256'][ds] == checksum, 'Source manifest mismatch')
        roster = {i: sites.pop((ds, seed, str(i))) for i in ALL}
        w = {i: int(s['train_n']) for i, s in roster.items()}
        n = {i: int(s['eval_n']) for i, s in roster.items()}
        check(sum(w.values()) == source['train'] and sum(n.values()) == source[split]
              and min(w.values()) >= 25 and min(n.values()) > 0
              and all(s['eval_split'] == split for s in roster.values()), 'Public data split')
        for case in CASES:
            r = runs.pop((ds, seed, case))
            faulty = ((client,) if case in ('overflow_1', 'unchecked_1') else
                      tuple(sorted((client, peers[-1]))) if case == 'overflow_2' else ())
            rejected = faulty if case != 'unchecked_1' else ()
            accepted = tuple(i for i in ALL if i not in rejected)
            commit = len(accepted) >= 4
            done = int(r['after_warmup_commits'])
            full = r['status'] == 'completed'
            check(int(r['client']) == client and r['eval_ids'] == text(peers) and
                  int(r['eval_n']) == sum(n[i] for i in peers) and r['eval_split'] == split
                  and isclose(float(r['client_weight_pct']), 100*w[client]/sum(w.values()))
                  and int(r['labels_changed_per_step']) == (w[client] if case == 'label_shift' else 0),
                  'Mismatched evaluation cohort')
            check(0 <= done < cfg['rounds'] and (
                (commit and full and done == cfg['rounds']-1) or
                (not commit and r['status'] == 'insufficient_contributors' and done == 0) or
                (r['status'] == 'preflight_no_fit' and done < cfg['rounds']-1)), 'Invalid endpoint')
            for metric in ('accuracy_pct', 'macro_f1_pct'):
                check(0 <= float(r[metric]) <= 100 if full else not r[metric], 'Invalid score')
                if full:
                    r[metric] = float(r[metric])
            attempts = done + int(r['status'] == 'insufficient_contributors')
            for k in ('after_warmup_commits', 'rejected_submissions', 'retries', 'nonzero_sign_steps'):
                r[k] = int(r[k])
            check(r['rejected_submissions'] == len(rejected)*attempts and
                  0 <= r['retries'] <= (done if case == 'overflow_1' else 0) and
                  0 <= r['nonzero_sign_steps'] <= (done if case == 'within_flip' else 0), 'Counts')
            verified.append(r)
            retry = changes = 0
            for step in range(2, attempts + 2):
                log = logs.pop((ds, seed, case, str(step)))
                check(log['client'] == str(client) and log['overflow_ids'] == text(faulty)
                      and log['checked'] == str(int(case != 'unchecked_1'))
                      and log['rejected_ids'] == text(rejected) and log['accepted_ids'] == text(accepted)
                      and log['included_ids'] == (text(accepted) if commit else '')
                      and int(log['mass']) == (sum(w[i] for i in accepted) if commit else 0)
                      and int(log['committed']) == int(commit), 'Incorrect roster or mass')
                first, final = int(log['scale_before']), int(log['scale_final'])
                check({first, final} <= {64, 128, 256, 512} and final >= first
                      and int(log['retry']) == int(final > first)
                      and log['nonzero_sign_change'] in ('0','1'), 'Incorrect scale or flag')
                retry += int(log['retry'])
                changes += int(log['nonzero_sign_change'])
                if cfg['pf_check'] and case != 'unchecked_1' and seed == seeds[0] and step == 2:
                    verify_attempts(proofs, case, log, 160 if split == 'test' else 16, sessions)
            check(retry == r['retries'] and changes == r['nonzero_sign_steps'], 'Step counts')
    check(not (sites or runs or logs or proofs), 'Extra data in trial')
    summary = summarize(verified)
    old = read(folder/'summary.csv')
    for actual, stored in zip(summary, old, strict=True):
        check(set(actual) == set(stored) and all(
            isclose(float(stored[k]), v, abs_tol=1e-10) if isinstance(v, float) else str(v) == stored[k]
            for k, v in actual.items()), 'Summary differs')
    print('PASS', folder.name, len(verified), 'runs,', len(sessions), 'PF-G1 attempt records')
    return summary


def verify_medical_references(folder):
    """Compare the earlier trials on identical partitions. Overflow uses post-check scale review."""
    prior = ROOT/'results/blocksys'
    scores = read(folder/'runs.csv')
    count = 0
    for ds in ('BreastMNIST', 'PneumoniaMNIST', 'VesselMNIST3D'):
        original = indexed(read(prior/'malicious'/ds/'runs.csv'), 'seed', 'case')
        reviewed = indexed(read(prior/'review'/ds/'runs.csv'), 'seed', 'case')
        for row in scores:
            if row['dataset'] != ds or row['case'] not in ('clean','unchecked_1','within_flip','overflow_1'):
                continue
            base = (reviewed[row['seed'], 'reviewed'] if row['case'] == 'overflow_1'
                    else original[row['seed'], row['case']])
            for metric in ('accuracy', 'macro_f1'):
                check(isclose(float(row[metric+'_pct']), float(base[metric+'_4_pct']),
                              rel_tol=0, abs_tol=1e-9), 'Earlier medical endpoint mismatch')
                count += 1
    check(count == 720, 'Missing medical reference')
    print('PASS', count, 'matched medical metrics')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path, nargs='?', help='Local trial directory, omit for archived data')
    a = p.parse_args()
    if a.folder:
        audit(a.folder)
    else:
        audit(ARCHIVE/'pilot')
        audit(ARCHIVE/'medical30')
        verify_medical_references(ARCHIVE/'medical30')


if __name__ == '__main__':
    main()
