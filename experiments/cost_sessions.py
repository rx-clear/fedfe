"""Paired independent encrypted rounds at the same medical model checkpoint."""
from time import perf_counter_ns

from fedfe.core.backend import init, md, model, np
from fedfe.core.output_data import save
from fedfe.crypto.cost_meter import Meter, elapsed_ns
from fedfe.crypto.verification import verification_pool
from fedfe.range_check.fixed31 import apply_personal, encode, encode_round
from fedfe.range_check.review import ScaleReview


# These are the three successful step-3 fixtures. They deliberately cover both
# branches, and are not a random sample of the frequency of scale changes.
FIXTURES = (('BreastMNIST',104),('PneumoniaMNIST',105),('VesselMNIST3D',101))
FOUR = (1,2,3,4)


def checkpoint(ds,seed):
    sites,head,state,w = init(ds,'non_iid',seed)
    d,local = model.local_updates(sites,head,state)
    head,state,valid = apply_personal(head,state,local,w,encode_round(d))
    md.verify(valid.all(), 'Invalid warm-up')
    delta,_ = model.local_updates(sites,head,state)
    head.setflags(write=False)
    delta.setflags(write=False)
    return head,delta,w


def execute(p,bp,ds,seed,trial,arm,position,head,delta,w):
    # Each branch has its own registration, ephemeral randomness and output.
    # Never ask the same secure session to release two answers.
    p.DIM = int(head.size)
    p.W.clear()
    p.W.update({i:int(w[i-1]) for i in p.U})
    system,gt = p.setup_system()
    reg = p.register_clients(system)
    stores = {i:p.LocalSlots(i) for i in p.U}
    batch = encode_round(delta, proof=True)
    md.verify(batch.accepted().all() and p.DIM==16, 'Expected five valid local source vectors')
    rule = ScaleReview(batch.reports) if arm=='reviewed' else None
    attempts,coordinates = [],[]
    with verification_pool(bp,1) as verifier:
        for attempt in (1,2):
            members = rule.members if rule else p.U
            scale = rule.scale if rule else batch.scale
            start = perf_counter_ns()
            for i in members:
                stores[i].fill(reg[2])
            offline = perf_counter_ns()-start
            start = perf_counter_ns()
            updates = {i:encode(delta[i-1],scale).tolist() for i in members}
            quant = perf_counter_ns()-start
            trace = {}
            bad = (5,) if attempt==1 else ()
            meter = Meter()
            result,accepted,_ = p.secure_round(head,updates,reg,gt,stores,None,1,False,
                scale=scale,previous_scale=None,verifier=verifier,test_invalid_proofs=bad,
                test_trace=trace,scale_review=rule,meter=meter)
            md.verify(accepted==FOUR and tuple(trace['uploads'])==tuple(trace['checked'])==members,
                      'Unexpected verification outcome')
            md.verify(all(len(stores[i].spent)==(1 if i==5 else attempt) for i in p.U),
                      'Wrong number of one-time secrets')
            prefix = dict(dataset=ds,seed=seed,trial=trial,arm=arm)
            rec = dict(**prefix,position=position,attempt=attempt,clients=len(members),scale=scale,
                       status=rule.state if rule else 'release',accepted='1 2 3 4',
                       responders=' '.join(map(str,trace['responses'])),
                       weights=' '.join(map(str,w)),mass=0,verified_rows=0,receipt='',
                       offline_ns=offline,quantize_ns=quant,online_ns=quant+elapsed_ns(meter.data),
                       **meter.data)
            attempts.append(rec)
            print(ds,trial,arm,attempt,rec['status'],round(rec['online_ns']/1e9,3),'s',flush=True)
            if result is None:
                md.verify(rule is not None and rule.state=='retry' and attempt==1
                          and not trace['responses'], 'Unintended release or failed round')
                continue
            z,new,_,info = result
            expected = encode_round(delta[:4], proof=True).scale if rule else batch.scale
            ref = w[:4] @ encode(delta[:4],expected)
            mass = int(w[:4].sum())
            md.verify(scale==expected and info['weight_sum']==mass and info['key_rows_verified']==2
                      and np.array_equal(z,ref) and np.array_equal(new,head+(ref/(mass*scale)).reshape(head.shape))
                      and tuple(trace['responses'])==FOUR, 'Final model or membership mismatch')
            rec.update(mass=mass,verified_rows=2,receipt=info['commit_digest'])
            coordinates = [dict(**prefix,coordinate=j+1,reference=int(ref[j]),decrypted=int(x))
                           for j,x in enumerate(z)]
            break
    md.verify(len(coordinates)==16,'No valid release')
    return attempts,coordinates


def sessions(a,p,bp):
    for ds,_ in FIXTURES:
        md.ensure_file(ds)
    # Non-measured miniature proof to initialize hashing and serialization paths.
    pub,sk = bp.new_example(1)
    md.verify(bp.verify(pub,*bp.prove(pub,sk,[1])),'Warm-up failed')
    logs,values = [],[]
    for rep in range(a.repeat):
        for idx,(ds,seed) in enumerate(FIXTURES):
            data = checkpoint(ds,seed)
            arms = ('original','reviewed') if (rep+idx)%2==0 else ('reviewed','original')
            for position,arm in enumerate(arms,1):
                print('START',ds,rep+1,arm,flush=True)
                rows,coords = execute(p,bp,ds,seed,rep+1,arm,position,*data)
                logs.extend(rows)
                values.extend(coords)
                save(a.out,'attempts.csv',logs)
                save(a.out,'coordinates.csv',values)
