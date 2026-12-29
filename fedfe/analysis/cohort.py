"""Check each aggregation against independent model integers and framed message sizes."""
import argparse
from itertools import product
import json
import math
from pathlib import Path
from statistics import median

from experiments.cohort import hashes
from experiments.cohort_inputs import INPUTS,SIZES,TASKS,SEED,digest
from fedfe.analysis.cost import FRAMES,STAGES,frame_reference
from fedfe.core.output_data import save
from fedfe.paths import RESULTS, RUNS

TRAIN = {'BreastMNIST':546,'PneumoniaMNIST':4708,'VesselMNIST3D':1335}
SCALES = (512,256,128,64)
MEASURES = ('setup_ms','registration_ms','offline_s','sharing_s','upload_s','server_accept_s',
            'proof_check_s','review_ms','recover_s','keycheck_s','decode_s','online_s','online_per_client_s',
            'selected_up_B','selected_down_B','selected_B','upload_up_B','sealed_both_B',
            'directory_digest_down_B','digest_pct','other_B','proof_B','ct_B','share_packets')
POST = ('accept','recover','keycheck','decode','terminal')


def require(condition,message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def valid_hex(value):
    return isinstance(value,str) and len(value)==64 and all(x in '0123456789abcdef' for x in value)


def verify_inputs():
    records = {}
    for c in read(INPUTS):
        ds,n = c['dataset'],c['n']
        require((ds,n) not in records and ds in TASKS and n in SIZES and c['seed']==SEED
                and valid_hex(c['partition_sha256']),'Invalid partition identity')
        w = c['weights']
        require(len(w)==n and all(type(k) is int and k>=4 for k in w) and sum(w)==TRAIN[ds],
                'Wrong training counts')
        require(len(c['head'])==16 and all(len(x)==1 and math.isfinite(x[0]) for x in c['head']),
                'Wrong head')
        r = c['reports']
        require(len(r)==n and all(type(a) is int and a in range(1,5) for a in r)
                and c['scale']==SCALES[max(r)-1] and c['final_scale']==SCALES[max(r[:-1])-1],
                'Inconsistent fit reports')
        retry = c['scale']!=c['final_scale']
        require(len(c['q'])==n and len(c['retry_q'])==(n-1 if retry else 0) and
                all(len(x)==16 and all(type(i) is int and -31<=i<=31 for i in x)
                    for x in c['q']+c['retry_q']),'Bad quantized data')
        records[ds,n] = c
    require(set(records)==set(product(TASKS,SIZES)),'Incomplete input grid')
    return records


# The published pre-distribution profiles are supported as a complete set.
STEP6_HASHES = {'configs/cohort_inputs.json': 'e8b44dc2a3f4b8c6d2bf35e636f418915b607ee41837e2c449750993e31e1197', 'experiments/cohort_worker.py': 'aef9dbbc898ec46d10b12a2fd11998695d5d758a4d697214a745cbe2534cde84', 'fedfe/range_check/review.py': '7a74eaed636f9a7ee30a6462061ffcce795c0d6f62ae558d4a07d5f5d80ac038', 'fedfe/crypto/cost_meter.py': '28c703a3bbbc19a734576ea768b6be85d1a4da958864d3f43f24ffbf94d95539', 'fedfe/crypto/protocol.py': '9db9415b2de7635671b7fcc9d7261c35c9abc4641ccabf4f2c83bbf569d095c5', 'fedfe/crypto/verification.py': '738537e76daefdca9b059b6c0b2c10241bd54b61ca68172b098264c53757525a', 'fedfe/crypto/block_proof.py': '05b9555bb42066c71a2df70b3b360705125f8ba27a5ebc6b8b657f5c606e2f48'}


def validate_config(cfg):
    require(cfg['version']==1 and cfg['hashes'] in (hashes(),STEP6_HASHES),'Input or implementation mismatch')
    for k,axis in [('datasets',TASKS),('sizes',SIZES)]:
        require(cfg[k] and len(set(cfg[k]))==len(cfg[k]) and
                all(type(t) is type(axis[0]) and t in axis for t in cfg[k]),'Invalid grid '+k)
    require(type(cfg['workers']) is int and 1<=cfg['workers']<=16 and type(cfg['repeat']) is int
            and 1<=cfg['repeat']<=100,'Bad run parameters')


def check_record(row,case,trial,seen,layout=None):
    ds,n = case['dataset'],case['n']
    ids = list(range(1,n+1))
    good = ids[:-1]
    weights = case['weights']
    expected = sum(weights[:-1])
    require((row['dataset'],row['n'],row['trial'],row['input_digest'])==(ds,n,trial,digest(case)),
            'Wrong test input')
    require((row['threshold'],row['fault_bound'],row['invalid'])==(3,2,n),'Wrong fault profile')
    require(row['weight_sum']==expected and row['effective_weights']==weights[:-1]+[0],
            'Invalid effective weights')
    require(row['key_rows']==2 and valid_hex(row['commit']) and row['commit'] not in seen,
            'Missing final verification or duplicate receipt')
    seen.add(row['commit'])
    require(all(type(row[k]) is int and row[k]>0 for k in ('setup_ns','registration_ns')),
            'Bad initialization or registration time')
    attempts = row['attempts']
    need = int(case['scale']!=case['final_scale'])
    require(len(attempts)==1+need,'Wrong attempt count')
    for idx,r in enumerate(attempts):
        roster = ids if not idx else good
        m = len(roster)
        release = idx==need
        # An alternative delivery policy changes routing, never the set of contributors.
        framed = (layout(roster,weights[:m],idx+1) if layout else frame_reference(tuple(weights[:m])))
        holders = framed.get('holders',roster)
        eligible = [i for i in good if i in holders]
        require(len(eligible)>=3,'Not enough qualified holders')
        require(r['attempt']==idx+1 and r['participants']==r['checked']==roster and r['accepted']==good
                and r['responses']==(eligible if release else []),'Wrong checked, accepted or responding set')
        require(r['status']==('release' if release else 'retry') and
                r['scale']==(case['final_scale'] if idx else case['scale']),'Wrong release or scale')
        require(valid_hex(r['session']) and r['session'] not in seen,'Session ID reused')
        seen.add(r['session'])
        stage = (*STAGES,'guard','accounting','offline','sharing','online')
        require(all(type(r[k+'_ns']) is int and
                    (r[k+'_ns']==0 if not release and k in POST else r[k+'_ns']>0)
                    for k in stage),'Timing missing or premature recovery')
        require(sum(r[k+'_ns'] for k in STAGES)==r['online_ns'] and r['sharing_ns']<=r['preflight_ns'],
                'Timing accounting mismatch')
        require((r['ct_B'],r['proof_B'],r['sealed_share_B'])==(768*m,14944*m,188*len(holders)*(m-1)),
                'Unexpected payload length')
        require(all(r.get(k)==v for k,v in framed.items()),'Framed byte mismatch')
    values = case['retry_q'] if need else case['q'][:-1]
    # Independent column-wise sum over accepted clients only.
    z = [sum(v*w for v,w in zip(col,weights[:-1],strict=True)) for col in zip(*values,strict=True)]
    require(len(z)==16 and z==row['decrypted']==row['reference'] and
            all(type(x) is int for x in row['decrypted']),'Decrypted integer differs from local aggregate')
    def total(k):
        return sum(r[k] for r in attempts)
    out = dict(dataset=ds,n=n,trial=trial,invalid=n,accepted=n-1,responses=len(attempts[-1]['responses']),threshold=3,
               attempts=len(attempts),scale=case['scale'],final_scale=case['final_scale'],
               samples=TRAIN[ds],excluded_samples=weights[-1],accepted_samples=expected,
               key_rows=2,matched_coordinates=16,setup_ms=row['setup_ns']/1e6,
               registration_ms=row['registration_ns']/1e6)
    for k in (*STAGES,'offline','online','sharing','guard','accounting'):
        out[k+'_s'] = total(k+'_ns')/1e9
    out['review_ms'] = total('review_ns')/1e6
    out['server_accept_s'] = sum(out[k+'_s'] for k in ('authentication','proof_check','review','accept'))
    out['online_per_client_s'] = out['online_s']/n
    for k in (*FRAMES,'ct_B','proof_B','sealed_share_B'):
        out[k] = total(k)
    out['selected_up_B'] = sum(out[k] for k in FRAMES[:3])
    out['selected_down_B'] = sum(out[k] for k in FRAMES[3:])
    out['selected_B'] = out['selected_up_B']+out['selected_down_B']
    out['share_packets'] = sum(len(a['participants'])*(len(a['participants'])-1) for a in attempts)
    out['sealed_both_B'] = out['sealed_share_B']*2
    # Only 32-byte hash fields within each complete directory sent to each recipient.
    out['directory_digest_down_B'] = sum(32*m*m*(m-1) for m in map(lambda a:len(a['participants']),attempts))
    if layout:
        out['share_packets'] = total('packet_count')
        out['directory_digest_down_B'] = total('hash_down_B')
        out['paths_B'] = total('paths_B')
    require(out['directory_digest_down_B']+out['sealed_share_B']+out.get('paths_B',0)<out['deposit_down_B'],
            'Directory decomposition inconsistent')
    out['digest_pct'] = 100*out['directory_digest_down_B']/out['selected_B']
    out['other_B'] = out['selected_B']-out['upload_up_B']-out['sealed_both_B']-out['directory_digest_down_B']-out.get('paths_B',0)
    return out


def group(rows):
    result = []
    for n in sorted({r['n'] for r in rows}):
        sample = [r for r in rows if r['n']==n]
        summary = dict(n=n,sessions=len(sample),invalid=n,accepted=n-1,
                       retries=sum(r['attempts']-1 for r in sample))
        for key in MEASURES:
            values = [r[key] for r in sample]
            summary[key] = median(values)
            summary['min_'+key],summary['max_'+key] = min(values),max(values)
        result.append(summary)
    return result


def audit(root,out,replay=False,figure=False):
    cfg = read(root/'config.json')
    validate_config(cfg)
    source = verify_inputs()
    require((root/'FINISHED.txt').read_text().strip()=='complete','Incomplete run')
    if replay:
        from experiments.cohort_inputs import regenerate
        require(regenerate()==read(INPUTS),'Image-based replay mismatch')
        print('PASS image-based recomputation of 15 training partitions')
    files = set((root/'samples').glob('*.json'))
    seen,rows,coords = set(),[],[]
    for n,ds,trial in product(sorted(cfg['sizes']),cfg['datasets'],range(1,cfg['repeat']+1)):
        path = root/'samples'/f'{ds}_{n:02}_{trial:03}.json'
        require(path in files,f'Missing session {path.name}')
        files.remove(path)
        row = read(path)
        rows.append(check_record(row,source[ds,n],trial,seen))
        for j,(a,b) in enumerate(zip(row['reference'],row['decrypted'],strict=True),1):
            coords.append(dict(dataset=ds,n=n,trial=trial,coordinate=j,reference=a,decrypted=b,difference=b-a))
    require(not files,'Unexpected sessions')
    summary = group(rows)
    meta = dict(status='PASS',sessions=len(rows),attempts=sum(r['attempts'] for r in rows),
                checked=sum(r['n']+(r['attempts']-1)*(r['n']-1) for r in rows),
                excluded=len(rows),accepted=sum(r['accepted'] for r in rows),
                verified_key_rows=2*len(rows),matched_coordinates=len(coords),
                max_integer_error=max(abs(r['difference']) for r in coords))
    out.mkdir(exist_ok=True,parents=True)
    for name,items in [('sessions',rows),('summary',summary),('coordinates',coords)]:
        save(out,name+'.csv',items)
    from fedfe.analysis.cohort_report import render
    (out/'report.html').write_text(render(cfg,meta,summary,rows),encoding='utf8')
    if figure:
        from fedfe.analysis.cohort_plot import plot
        plot(out,summary)
    (out/'audit.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')
    print(meta)
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run',type=Path,nargs='?',default=RUNS/'cohort')
    ap.add_argument('--out',type=Path)
    ap.add_argument('--replay',action='store_true',help='Read and independently regenerate public inputs from images')
    ap.add_argument('--figure',action='store_true',help='Export SVG and PNG figures')
    args = ap.parse_args()
    out = args.out or args.run/'summary'
    if out.resolve().is_relative_to(RESULTS.resolve()):
        ap.error("Choose an output directory outside results/ with --out")
    if out.resolve() in (args.run.resolve(),(args.run/'samples').resolve()):
        ap.error('Keep summaries separate from the raw inputs')
    audit(args.run,out,args.replay,args.figure)


if __name__=='__main__':
    main()
