"""Pair a fixed31-v1 rerun with the archived six-profile training logs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from fedfe.analysis.audit_base import ARCHIVED_PROFILES, check, profiles_for_config
from fedfe.paths import RESULTS
from fedfe.range_check.fixed31 import PROFILES


def summarise(directory):
    archive = RESULTS / 'dynamic'
    cfg, old_cfg = [json.loads((p / 'config.json').read_text(encoding='utf-8'))
                    for p in (directory, archive)]
    check(profiles_for_config(cfg) == PROFILES and
          profiles_for_config(old_cfg) == ARCHIVED_PROFILES, 'Unexpected profile tables')
    fields = ['rounds', 'minimum', 'clients', 'split', 'alpha', 'head_steps', 'head_lr',
              'encoder_lr', 'scenario', 'server_check', 'client_clipping', 'source_commit']
    check(all(cfg[k] == old_cfg[k] for k in fields), 'Different training settings')
    check(set(cfg['seeds']) <= set(old_cfg['seeds']), 'Use the archived seeds 101 to 130')
    check(set(cfg['datasets']) <= set(old_cfg['datasets']), 'Unknown dataset')
    groups = []
    for ds in cfg['datasets']:
        def read(root, name, keys):
            path = root / ds
            check((path / 'FINISHED.txt').is_file(), f'Incomplete training for {ds}')
            x = pd.read_csv(path / (name + '.csv'))
            x = x[x.seed.isin(cfg['seeds'])]
            if 'target' in x:
                x = x[x.target.isin(cfg['targets'])]
            return x.set_index(keys, verify_integrity=True).sort_index()

        def pair(name, keys):
            a, b = [read(root, name, keys) for root in (archive, directory)]
            check(a.index.equals(b.index), f'Unpaired {ds} {name}')
            return a, b

        old_sites, sites = pair('sites', ['seed', 'client'])
        check(old_sites.equals(sites), 'Client counts or class allocations differ')
        runs = pair('runs', ['target', 'seed'])
        logs = pair('rounds', ['target', 'seed', 'round'])
        check(logs[1].limit.eq(31).all(), 'New records must have B=31')
        for target in cfg['targets']:
            old, new = [frame.loc[target] for frame in runs]
            a, b = [frame.loc[target] for frame in logs]
            n = len(new)
            check(n == len(cfg['seeds']) and len(b) == n * cfg['rounds'], 'Incomplete pairs')
            diff = new.accuracy_pct - old.accuracy_pct
            half = t.ppf(.975, n - 1) * diff.std() / np.sqrt(n) if n > 1 else np.nan
            changed = a.included_ids.ne(b.included_ids)
            if target == 5:
                check(not changed.any() and a.scale.equals(b.scale), 'Changed Dynamic5 path')
                for col in ['accuracy_pct', 'macro_f1_pct']:
                    check(np.allclose(new[col], old[col], atol=1e-10, rtol=0), f'Changed {col}')
            groups.append(dict(dataset=ds, target=target, seeds=n, submissions=int(new.submissions.sum()),
                               old_rejected=int(a.rejected.sum()), new_rejected=int(b.rejected.sum()),
                               changed_member_rounds=int(changed.sum()), changed_scale_rounds=int(a.scale.ne(b.scale).sum()),
                               old_accuracy_pct=old.accuracy_pct.mean(), new_accuracy_pct=new.accuracy_pct.mean(),
                               paired_gain_pp=diff.mean(), ci95_low_pp=diff.mean()-half, ci95_high_pp=diff.mean()+half,
                               old_macro_f1_pct=old.macro_f1_pct.mean(), new_macro_f1_pct=new.macro_f1_pct.mean()))
    return pd.DataFrame(groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='Verified 50-round dynamic output')
    args = parser.parse_args()
    if args.directory.resolve().is_relative_to(RESULTS.resolve()):
        parser.error('Use python -m fedfe audit-paper for the immutable archive')
    table = summarise(args.directory)
    table.to_csv(args.directory / 'migration.csv', index=False, encoding='utf-8-sig', float_format='%.9f')
    print(table.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
