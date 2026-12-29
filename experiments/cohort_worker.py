"""One complete FedFE session per isolated child process. No secret material is saved."""
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

from experiments.cohort_inputs import INPUTS,digest
from fedfe.crypto.cost_meter import Meter,elapsed_ns
from fedfe.crypto.verification import verification_pool
from fedfe.range_check.review import ScaleReview
from fedfe.sources import crypto_modules


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def execute(case,trial,mode=None):
    from fedfe.crypto.distribution import Distribution
    delivery = Distribution(mode,(case['dataset'],case['seed'],trial)) if mode else None
    p,bp = crypto_modules()
    n = case['n']
    # Process isolation is required: the historical simulator uses module globals.
    p.U = tuple(range(1,n+1))
    p.W.clear()
    p.W.update(enumerate(case['weights'],1))
    check((p.T,p.F,p.DIM,p.L,p.H)==(3,2,16,-31,31),'Unexpected protocol profile')
    expected = p.U[:-1]
    head = np.array(case['head'],dtype=np.float64)
    check(len(p.W)==n and head.shape==(16,1),'Missing data')
    rule = ScaleReview(case['reports'],roster_size=n)
    check(rule.members==p.U and rule.scale==case['scale'],'Bad first scale')
    # Warm the proof path, independent of the measured session.
    temp,key = bp.new_example(1,32,'joint')
    check(bp.verify(temp,*bp.prove(temp,key,[1])),'Warm-up')
    start = perf_counter_ns()
    system,gt = p.setup_system()
    setup = perf_counter_ns()-start
    start = perf_counter_ns()
    registration = p.register_clients(system)
    registration_ns = perf_counter_ns()-start
    stores = {i:p.LocalSlots(i) for i in p.U}
    attempts = []
    with verification_pool(bp,1) as verifier:
        for j in (1,2):
            ids = rule.members
            scale = rule.scale
            invalid = (n,) if j==1 else ()
            values = case['q'] if j==1 else case['retry_q']
            updates = dict(zip(ids,values,strict=True))
            start = perf_counter_ns()
            for i in ids:
                stores[i].fill(registration[2])
            offline = perf_counter_ns()-start
            trace = {}
            meter = Meter()
            result,S,parts = p.secure_round(head,updates,registration,gt,stores,None,1,False,
                scale=scale,previous_scale=None,verifier=verifier,test_invalid_proofs=invalid,
                test_trace=trace,scale_review=rule,meter=meter,distribution=delivery)
            check(S==expected and tuple(trace['checked'])==tuple(trace['uploads'])==ids,
                  'Incorrect submission checks')
            check(all(len(stores[i].spent)==(1 if i==n else j) for i in p.U),'Slot consumption')
            share_ns = round(next(t for k,t in parts.items() if k.startswith('R1 '))*1e9)
            attempts.append(dict(attempt=j,scale=scale,participants=list(ids),status=rule.state,
                                 checked=trace['checked'],accepted=list(S),responses=trace['responses'],
                                 session=trace['session'],offline_ns=offline,sharing_ns=share_ns,
                                 online_ns=elapsed_ns(meter.data),**meter.data))
            if result is None:
                check(j==1 and rule.state=='retry' and not trace['responses'],'Unexpected abort')
                continue
            z,new,_,info = result
            mass = sum(case['weights'][:-1])
            target = [sum(case['weights'][i]*values[i][k] for i in range(n-1)) for k in range(16)]
            expected_holders = expected if delivery is None else tuple(
                i for i in delivery.holders(ids,1,j) if i in expected)
            check(rule.state=='release' and scale==case['final_scale'] and
                  tuple(trace['responses'])==expected_holders and info['weight_sum']==mass and
                  info['key_rows_verified']==2 and info['retransmits']==0 and
                  list(map(int,info['effective_weights'].split()))==case['weights'][:-1]+[0] and
                  z.tolist()==target and np.array_equal(new,head+(z/(mass*scale)).reshape(head.shape)),
                  'Weighted sum, verification or model mismatch')
            return dict(dataset=case['dataset'],n=n,trial=trial,input_digest=digest(case),
                        threshold=p.T,fault_bound=p.F,invalid=n,setup_ns=setup,
                        registration_ns=registration_ns,attempts=attempts,weight_sum=mass,
                        key_rows=info['key_rows_verified'],effective_weights=case['weights'][:-1]+[0],
                        reference=target,decrypted=z.tolist(),commit=info['commit_digest'])
    raise RuntimeError('No valid output')


if __name__=='__main__':
    dataset,n,trial = sys.argv[1:4]
    cases = json.loads(INPUTS.read_text(encoding='utf8'))
    case = next(r for r in cases if r['dataset']==dataset and r['n']==int(n))
    print(json.dumps(execute(case,int(trial),sys.argv[4] if len(sys.argv)>4 else None)))
