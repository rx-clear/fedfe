"""Rebuild submitted-only sums at the observed scales, excluding site 5 after warm-up."""
import argparse
from pathlib import Path

from fedfe.analysis.malicious import config, read, ints
from fedfe.core.backend import init, model, np, md
from fedfe.core.output_data import save
from fedfe.paths import RUNS
from fedfe.range_check.fixed31 import SCALES


def replay(root):
    cfg = config(root)
    rows = []
    for ds in cfg['datasets']:
        trace = {(int(r['seed']), int(r['step'])):r for r in read(root/ds/'rounds.csv')
                 if r['case']=='overflow_1'}
        scores = {int(r['seed']):r for r in read(root/ds/'runs.csv') if r['case']=='overflow_1'}
        for seed in cfg['seeds']:
            sites, head, state, w = init(ds,'non_iid',seed)
            different = 0
            for step in range(1, cfg['rounds']+1):
                n = 5 if step==1 else 4
                # Starting at step 2 the fifth update and fifth local state are not computed.
                delta, state = model.local_updates(sites[:n],head,state[:n])
                logged = trace[seed,step]
                scale = int(logged['scale'])
                best = next(s for s in SCALES if np.max(abs(np.rint(s*delta))) <= 31)
                md.verify(scale in SCALES and scale<=best and (step>1 or scale==best), 'Invalid scale')
                different += int(best != scale)
                # Reimplement rounding and weighting without apply_personal or the acceptance mask.
                ref = [sum(int(w[i])*round(float(delta[i,j])*scale) for i in range(n))
                       for j in range(head.size)]
                mass = sum(map(int,w[:n]))
                md.verify(ints(logged['numerator']) == tuple(ref) and int(logged['committed_weight'])==mass,
                          f'Four-client reference mismatch at {ds}, seed {seed}, step {step}')
                head = head+(np.asarray(ref)/(mass*scale)).reshape(head.shape)
            metrics = model.evaluate(sites[:4], head, state)
            for k in ('accuracy','macro_f1'):
                md.verify(abs(100*metrics[k]-float(scores[seed][k+'_4_pct'])) < 1e-10, 'Metric mismatch')
            rows.append(dict(dataset=ds,seed=seed,after_warmup=cfg['rounds']-1,
                             matched_coordinates=(cfg['rounds']-1)*head.size, different_scales=different,
                             accuracy_4_pct=100*metrics['accuracy'],macro_f1_4_pct=100*metrics['macro_f1']))
        print(ds, 'PASS', sum(x['different_scales'] for x in rows if x['dataset']==ds), flush=True)
    save(root,'four_client_replay.csv',rows)
    print('Matched coordinates:',sum(r['matched_coordinates'] for r in rows))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory',type=Path,nargs='?',default=RUNS/'malicious')
    from fedfe.analysis.workspace import analysis_dir
    with analysis_dir(ap.parse_args().directory, "malicious") as working:
        replay(working)


if __name__ == '__main__':
    main()
