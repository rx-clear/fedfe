"""Matched medical runs and fixed-input counterfactuals for post-verification scale selection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from fedfe.core.backend import init, model, md, np
from fedfe.core.output_data import save
from fedfe.paths import RUNS
from fedfe.range_check.fixed31 import SCALES, encode, encode_round, apply_personal
from fedfe.range_check.review import ScaleReview

ALL = (1, 2, 3, 4, 5)
FOUR = ALL[:4]


def text(items):
    return ' '.join(map(str,items))


def evaluate_attempt(delta, weights, reports, invalid=(), fail_again=()):
    """Plaintext simulation. Only tests inject an oversized first coordinate.
    This receiver checks actual integers. The report itself cannot admit a row.
    """
    rule = ScaleReview(reports)
    attempts = []
    context = ('single-model-step', tuple(weights))
    for j in (1, 2):
        scale = rule.scale
        _, members, _ = rule.begin(context, scale)
        ix = np.array(members)-1
        q = encode(delta[ix], scale)
        for client in invalid if j == 1 else fail_again:
            if client in members:
                q[members.index(client),0] = 32
        valid = ((q >= -31) & (q <= 31)).all(axis=1)
        accepted = tuple(i for i, ok in zip(members,valid,strict=True) if ok)
        action = rule.decide(accepted)
        attempts.append((members, scale, accepted, action))
        if action == 'retry':
            continue
        if action == 'abort':
            return attempts, None, 0
        w = weights[ix[valid]]
        return attempts, w @ q[valid], int(w.sum())
    raise ValueError('Unterminated review')


def reference(delta, weights):
    """Independent oracle. No preflight reports or rejected client as inputs."""
    scale = next(s for s in SCALES if np.max(np.abs(np.rint(delta*s))) <= 31)
    vals = np.array([[round(float(v)*scale) for v in row] for row in delta],dtype=np.int64)
    numerator = np.array([sum(int(n)*int(x) for n,x in zip(weights,col,strict=True))
                          for col in vals.T], dtype=np.int64)
    return scale, numerator, sum(map(int, weights))


def mae(delta, scale):
    return float(np.abs(np.rint(delta*scale)/scale-delta).mean())


def train(job):
    ds, seed, rounds = job
    sites, head0, state0, w = init(ds,'non_iid',seed)
    base = dict(dataset=ds,seed=seed)
    logs, finals = [], []
    for case in ('original','reviewed','clean'):
        head, state = head0.copy(), list(state0)
        for step in range(1,rounds+1):
            delta, candidates = model.local_updates(sites,head,state)
            delta.setflags(write=False)
            batch = encode_round(delta, target=5)
            md.verify(batch.accepted().all() and batch.limit==31 and batch.clipped==0,'Unexpected clean bound')
            attack = step > 1 and case != 'clean'
            n = 4 if attack else 5
            expected = ALL[:n]
            oracle, ref, truth_mass = reference(delta[:n],w[:n])
            repeats = 0
            alternatives, scales = [], []
            if case == 'original':
                if attack:
                    batch.values[4,0] = 32
                new, next_state, mask = apply_personal(head,state,candidates,w,batch)
                md.verify(tuple(i for i in ALL if mask[i-1])==expected, 'Old receiver list mismatch')
                z, mass = w[mask] @ batch.values[mask], int(w[mask].sum())
                scale = batch.scale
            else:
                tries, z, mass = evaluate_attempt(delta,w,batch.reports,(5,) if attack else ())
                repeats = len(tries)-1
                scale = tries[-1][1]
                md.verify(tries[-1][2:] == (expected,'release') and tries[0][1]==batch.scale,
                          'Review decision mismatch')
                md.verify(scale==oracle and np.array_equal(z,ref), 'Reference mismatch')
                new = head + (z/(mass*scale)).reshape(head.shape)
                next_state = [candidates[i] if i<n else state[i] for i in range(5)]
                if attack:
                    # Re-evaluate this exact state with each possible fit report for
                    # client 5. Its actual submission fails the independent check.
                    for report in range(1,5):
                        alt, az, am = evaluate_attempt(delta,w,batch.reports[:4]+(report,), (5,))
                        md.verify(alt[-1][2:] == (FOUR,'release') and am==mass
                                  and alt[-1][1]==oracle and np.array_equal(az, ref), 'Report sensitivity')
                        alternatives.append(len(alt)-1)
                        scales.append(alt[0][1])
            md.verify(mass==truth_mass and np.array_equal(z,w[:n]@encode(delta[:n],scale)),
                      'Weight or aggregate mismatch')
            md.verify(np.array_equal(new,head+(z/(mass*scale)).reshape(head.shape)), 'Update mismatch')
            md.verify(all(next_state[i] is (candidates[i] if i<n else state[i]) for i in range(5)),
                      'Unexpected private update')
            logs.append(dict(**base,case=case,step=step,reports=text(batch.reports),weights=text(w),
                             provisional=batch.scale,final=scale,oracle=oracle,redone=repeats,
                             extra_uploads=4*repeats,included=text(expected),mass=mass,numerator=text(z),
                             reference=text(ref),mae_provisional=mae(delta[:n],batch.scale),
                             mae_final=mae(delta[:n],scale),counterfactual_scales=text(scales),
                             counterfactual_redone=text(alternatives)))
            head,state = new,next_state
        scores = model.evaluate(sites[:4],head,state[:4])
        finals.append(dict(**base,case=case,accuracy_4_pct=100*scores['accuracy'],
                           macro_f1_4_pct=100*scores['macro_f1']))
    return logs, finals


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--datasets', nargs='+',choices=list(md.SETS),default=list(md.SETS))
    ap.add_argument('--seeds',nargs='+',type=int,default=list(range(101,131)))
    ap.add_argument('--rounds',type=int,default=50)
    ap.add_argument('--workers',type=int,default=2)
    ap.add_argument('--out',type=Path,default=RUNS/'review')
    a = ap.parse_args()
    if (min(a.seeds)<0 or a.rounds<2 or a.workers<1
            or any(len(v)!=len(set(v)) for v in (a.datasets,a.seeds))):
        ap.error('Use unique datasets and seeds, nonnegative seeds, positive workers and at least two rounds')
    for ds in a.datasets:
        md.ensure_file(ds)
    a.out.mkdir(parents=True,exist_ok=False)
    cfg = dict(vars(a),policy='review-v1',scales=SCALES,limit=31,minimum=4,target=5,
               split='non_iid',alpha=.5,attack_start=2,bad_client=5,overflow=32,
               direction_verification=False,client_clipping=False,evaluation='validation clients 1-4',
               numpy=np.__version__,input_sha256={d:md.SETS[d][2] for d in a.datasets})
    (a.out/'config.json').write_text(json.dumps(cfg,indent=2,default=str), encoding='utf-8')
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for ds in a.datasets:
            dest = a.out/ds
            dest.mkdir()
            logs, finals = [], []
            for pos,(trace,scores) in enumerate(pool.map(train,[(ds,s,a.rounds) for s in a.seeds]),1):
                logs.extend(trace)
                finals.extend(scores)
                print(ds,pos,'/',len(a.seeds),flush=True)
            save(dest,'rounds.csv',logs)
            save(dest,'runs.csv',finals)
    (a.out/'FINISHED.txt').write_text('complete\n',encoding='utf-8')


if __name__ == '__main__':
    main()
