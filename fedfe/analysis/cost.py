"""Offline consistency checks and descriptive statistics for FedFE costs."""
import argparse
import csv
import hashlib
from itertools import product
from functools import lru_cache
import json
from pathlib import Path
from statistics import median

import msgpack

from fedfe.core.output_data import save
from fedfe.paths import RESULTS, CONFIGS, RUNS
from fedfe.analysis.paper_versions import BLOCK, COST_PROTOCOL

DATASETS = ('BreastMNIST','PneumoniaMNIST','VesselMNIST3D')
LAYOUTS = ('coord','linear','joint')
# Seed, initial scale, agreed scale, public training counts at the step-3 fixtures.
PAIRS = {
    'BreastMNIST': (104,256,512,(174,184,32,87,69)),
    'PneumoniaMNIST': (105,256,512,(225,2211,571,203,1498)),
    'VesselMNIST3D': (101,512,512,(432,298,55,139,411)),
}
STAGES = ('preflight','upload','authentication','proof_check','review','accept','recover',
          'keycheck','decode','terminal')
FRAMES = ('vote_up_B','deposit_up_B','upload_up_B','vote_down_B','deposit_down_B')
# The first micro-only run used the uninstrumented secure_round. It does not
# execute that function. Its setup, registration and offline paths are unchanged.
PRIOR = '80f6718a635d011644cb6ea8feefe9ff804e4f7bea0b229837a1dbb3f04ec763'


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def config(root,kind):
    check((root/'FINISHED.txt').is_file(),f'Incomplete {kind} run')
    cfg = json.loads((root/'config.json').read_text(encoding='utf8'))
    check(cfg['part']==kind and cfg['serial'] is True and cfg['protocol']=='review-v1'
          and cfg['repeat']>=1 and cfg['setup_repeat']>=1,'Wrong configuration')
    check(cfg['fixtures_sha256']==hashlib.sha256((CONFIGS/'fixtures.json').read_bytes()).hexdigest(),
          'Public vector manifest mismatch')
    m = json.loads((CONFIGS/'backend.json').read_text(encoding='utf8'))['modules']
    pairs = {(m['block_proof']['bundled_sha256'], m['protocol']['bundled_sha256']),
             (BLOCK, COST_PROTOCOL)}
    if kind == 'micro':
        pairs.add((BLOCK, PRIOR))
    check((cfg['block_sha256'], cfg['protocol_sha256']) in pairs, 'Backend version mismatch')
    return cfg


def size(mode,d,width):
    check(mode in LAYOUTS and d>0 and width>0 and (mode!='coord' or width==1),'Layout settings')
    # six binary terms, two response scalars per coordinate, one shared challenge
    # and two shared response scalars per block
    bit_bytes = 48 + (3 if mode=='joint' else 4)*32
    return d*(6*bit_bytes+2*32) + 3*32*((d+width-1)//width)


def stats(label,values,group):
    return dict(group=group,metric=label,n=len(values),median_ms=median(values)/1e6,
                min_ms=min(values)/1e6,max_ms=max(values)/1e6)


def micro(root):
    cfg = config(root,'micro')
    fixtures = json.loads((CONFIGS/'fixtures.json').read_text(encoding='utf8'))
    setup = rows(root/'setup.csv')
    check([int(r['trial']) for r in setup]==list(range(1,cfg['setup_repeat']+1))
          and all(int(r['clients'])==5 for r in setup),'Setup runs')
    times,summary,contrast = [],[],[]
    for key in ('setup','registration','slots'):
        for suffix in ('','_cpu'):
            vals = [int(r[key+suffix+'_ns']) for r in setup]
            check(min(vals)>0,'Missing setup sample')
            times.append(stats(key+suffix,vals,'once' if key!='slots' else 'offline'))
    logs = rows(root/'proofs.csv')
    trials = range(1,cfg['repeat']+1)
    expected = [(ds,trial,mode) for trial in trials
                for idx in range(3) for ds in [DATASETS[(trial-1+idx)%3]]
                for j in range(3) for mode in [LAYOUTS[(trial-1+DATASETS.index(ds)+j)%3]]]
    check([(r['dataset'],int(r['trial']),r['mode']) for r in logs]==expected,'Unpaired layout grid')
    for i,r in enumerate(logs):
        ds,mode = r['dataset'],r['mode']
        f = fixtures[ds]
        width = 1 if mode=='coord' else 32
        check(int(r['seed'])==f['seed'] and int(r['model_step'])==f['round'] and
              int(r['client'])==1 and int(r['scale'])==f['scale'] and int(r['d'])==f['dim']==16
              and int(r['order'])==i%3+1 and int(r['width'])==width and
              int(r['blocks'])==(16+width-1)//width and r['verified']=='1','Input or proof check')
        check(int(r['ct_B'])==16*48 and int(r['proof_B'])==size(mode,16,width),'Proof byte count')
        pieces = [int(r[k+'_ns']) for k in ('bases','cipher','serialize','proof_other')]
        check(min(pieces)>0 and sum(pieces)==int(r['generate_ns']) and
              min(int(r[k+'_ns']) for k in ('generate_cpu','verify','verify_cpu'))>0,'Timing reconciliation')
    for mode in LAYOUTS:
        sub = [r for r in logs if r['mode']==mode]
        for field in ('generate','generate_cpu','bases','cipher','serialize','proof_other','verify','verify_cpu'):
            times.append(stats(field,[int(r[field+'_ns']) for r in sub],mode))
        b = int(sub[0]['proof_B'])
        summary.append(dict(mode=mode,trials=len(sub),ciphertext_B=768,proof_B=b,combined_B=b+768,
                            proof_saving_pct=100*(1-b/19456),combined_saving_pct=100*(1-(768+b)/20224),
                            gen_ms=median(int(r['generate_ns']) for r in sub)/1e6,
                            verify_ms=median(int(r['verify_ns']) for r in sub)/1e6))
    for ds,trial in product(DATASETS,trials):
        arm = {r['mode']:r for r in logs if r['dataset']==ds and int(r['trial'])==trial}
        for mode in LAYOUTS[1:]:
            change = dict(dataset=ds,trial=trial,layout=mode)
            for key in ('generate','verify'):
                a,b = (int(arm[k][key+'_ns']) for k in ('coord',mode))
                change[key+'_delta_ms']=(b-a)/1e6
                change[key+'_saving_pct']=100*(1-b/a)
            contrast.append(change)
    return times,summary,contrast


@lru_cache(maxsize=512)
def frame_reference(weights):
    """Rebuild the lengths independently with empty fixed-width byte strings."""
    ids = tuple(range(1,len(weights)+1))
    def frame(x):
        return 4+len(msgpack.packb(x,use_bin_type=True))
    votes = [[[i,weights[i-1],bytes(32)],bytes(64)] for i in ids]
    directory = [[[bytes(48)]*2,[bytes(48)]*3,[[j,bytes(32)] for j in ids if j!=i],bytes(64)]
                 for i in ids]
    peers = lambda i:[[j,bytes(188)] for j in ids if j!=i]
    upload = [[bytes(768),bytes(14944)],[bytes(96)]*2,[bytes(32)]*8,bytes(64)]
    return dict(vote_up_B=sum(map(frame,votes)),
                deposit_up_B=sum(frame([directory[i-1],peers(i)]) for i in ids),
                upload_up_B=len(ids)*frame(upload),
                vote_down_B=len(ids)*frame([votes,bytes(64)]),
                deposit_down_B=sum(frame([directory,bytes(64),peers(i)]) for i in ids))


def sessions(root,previous=None):
    cfg = config(root,'sessions')
    trace,coords = rows(root/'attempts.csv'),rows(root/'coordinates.csv')
    grid = {(ds,t,arm):[] for ds,t,arm in product(DATASETS,range(1,cfg['repeat']+1),('original','reviewed'))}
    for r in trace:
        key = (r['dataset'],int(r['trial']),r['arm'])
        check(key in grid,'Unknown session')
        grid[key].append(r)
    records = {}
    for c in coords:
        key = (c['dataset'],int(c['trial']),c['arm'],int(c['coordinate']))
        check(key not in records and int(c['seed'])==PAIRS[c['dataset']][0]
              and int(c['reference'])==int(c['decrypted']),'Wrong decrypted coordinate')
        records[key] = int(c['decrypted'])
    check(set(records)=={(*k,j) for k in grid for j in range(1,17)},'Missing coordinate')
    totals,seen = [],set()
    reference = {}
    if previous:
        for ds in DATASETS:
            seed = PAIRS[ds][0]
            for r in rows(previous/ds/'rounds.csv'):
                if int(r['step'])==2 and int(r['seed'])==seed and r['case'] in ('reviewed','original'):
                    reference[ds,r['case']] = (int(r['final']),tuple(map(int,r['numerator'].split())))
    for key,attempts in grid.items():
        ds,trial,arm = key
        seed,initial,final,weights = PAIRS[ds]
        needs = int(arm=='reviewed' and initial!=final)
        phase = (trial-1+DATASETS.index(ds))%2
        position = (phase+1) if arm=='original' else (2-phase)
        check(len(attempts)==1+needs,'Wrong attempt count')
        for idx,r in enumerate(attempts):
            commit = idx==needs
            n = 4 if idx else 5
            check(int(r['seed'])==seed and int(r['position'])==position and int(r['attempt'])==idx+1
                  and int(r['clients'])==n and int(r['scale'])==(final if idx else initial)
                  and tuple(map(int,r['weights'].split()))==weights and r['accepted']=='1 2 3 4',
                  'Input mismatch')
            check(r['status']==('release' if commit else 'retry') and
                  r['responders']==('1 2 3 4' if commit else '') and
                  int(r['mass'])==(sum(weights[:4]) if commit else 0)
                  and int(r['verified_rows'])==(2 if commit else 0),'Release mismatch')
            if commit:
                check(len(r['receipt'])==64 and r['receipt'] not in seen,'Invalid receipt')
                seen.add(r['receipt'])
            else:
                check(not r['receipt'],'Premature receipt')
            check((int(r['ct_B']),int(r['proof_B']),int(r['sealed_share_B']))==
                  (768*n,14944*n,n*(n-1)*188),'Payload mismatch')
            expect = frame_reference(weights[:n])
            check(all(int(r[k])==v for k,v in expect.items()),'Framing mismatch')
            check(all(int(r[k+'_ns'])>0 for k in ('offline','quantize','guard','accounting','upload',
                                                   'authentication','proof_check','preflight')), 'Missing timing')
            check(all((int(r[k+'_ns'])>0 if commit else int(r[k+'_ns'])==0)
                      for k in ('accept','recover','keycheck','decode','terminal')), 'Inconsistent stage')
            check((int(r['review_ns'])>0 if arm=='reviewed' else int(r['review_ns'])==0)
                  and int(r['online_ns'])==sum(int(r[k+'_ns']) for k in (*STAGES,'quantize')), 'Online timing')
        z = tuple(records[(*key,j)] for j in range(1,17))
        check(max(map(abs,z))<=31*sum(weights[:4]), 'Weighted integer range')
        if previous:
            check(reference.get((ds,arm))==(int(attempts[-1]['scale']),z), 'Independent reference mismatch')
        def total(field):
            return sum(int(r[field]) for r in attempts)
        out = dict(dataset=ds,trial=trial,arm=arm,attempts=len(attempts),final_scale=int(attempts[-1]['scale']))
        for col in (*STAGES,'offline','quantize','online','guard','accounting'):
            out[col+'_ms'] = total(col+'_ns')/1e6
        out['server_accept_ms'] = sum(out[k+'_ms'] for k in ('authentication','proof_check','review','accept'))
        out['online_plus_offline_ms'] = out['online_ms']+out['offline_ms']
        out['retry_online_ms'] = int(attempts[-1]['online_ns'])/1e6 if needs else 0.
        for k in (*FRAMES,'ct_B','proof_B','sealed_share_B'):
            out[k] = total(k)
        out['selected_up_B'] = sum(out[k] for k in FRAMES[:3])
        out['selected_down_B'] = sum(out[k] for k in FRAMES[3:])
        out['selected_B'] = out['selected_up_B']+out['selected_down_B']
        totals.append(out)
    paired = []
    for a,b in zip(totals[::2],totals[1::2],strict=True):
        check(a['dataset']==b['dataset'] and a['trial']==b['trial'],'Paired keys')
        pair = dict(dataset=a['dataset'],trial=a['trial'],changed=int(b['attempts']==2),
                    original_ms=a['online_ms'],reviewed_ms=b['online_ms'],second_attempt_ms=b['retry_online_ms'],
                    original_selected_B=a['selected_B'],reviewed_selected_B=b['selected_B'])
        for k in ('online_ms','offline_ms','server_accept_ms','upload_ms','selected_up_B','selected_down_B',
                  'selected_B','ct_B','proof_B','sealed_share_B','upload_up_B'):
            pair['delta_'+k]=b[k]-a[k]
        paired.append(pair)
    return totals,paired


def length_table():
    for d in (1,16,32,33,160,1024,10000,100000):
        cfg = {m:size(m,d,1 if m=='coord' else 32) for m in LAYOUTS}
        yield dict(d=d,blocks=(d+31)//32,ct_B=48*d,**{m+'_B':v for m,v in cfg.items()},
                   grouping_saved_B=cfg['coord']-cfg['linear'],
                   joint_saved_B=cfg['linear']-cfg['joint'],
                   combined_saved_pct=100*(1-(48*d+cfg['joint'])/(48*d+cfg['coord'])))


def projection(previous):
    """Conditional byte budget from step-3 simulations. No time extrapolation."""
    out = []
    for ds in DATASETS:
        # Support smaller local reruns. Every seed must cover the same round grid.
        seen = set()
        total = dict(rounds=0,retries=0,stress_retries=0,base_uploads=0,extra_uploads=0,
                     base_selected_B=0,extra_selected_B=0,stress_extra_selected_B=0)
        for r in rows(previous/ds/'rounds.csv'):
            if r['case']!='reviewed' or int(r['step'])==1:
                continue
            idx = int(r['seed']),int(r['step'])
            weights = tuple(map(int,r['weights'].split()))
            retry = int(r['redone'])
            stress = tuple(map(int,r['counterfactual_redone'].split()))
            reports = tuple(map(int,r['reports'].split()))
            scales = (512,256,128,64)
            check(len(reports)==5 and all(1<=x<=4 for x in reports),'Expected five encodable reports')
            provisional = scales[max(reports)-1]
            final = scales[max(reports[:4])-1]
            check(idx not in seen and r['dataset']==ds and len(weights)==5 and min(weights)>0
                  and r['included']=='1 2 3 4' and int(r['mass'])==sum(weights[:4])
                  and (int(r['provisional']),int(r['final']))==(provisional,final)
                  and retry==int(final>provisional)
                  and int(r['extra_uploads'])==4*retry and len(stress)==4
                  and stress==tuple(int(final>s) for s in scales),'Invalid review history')
            seen.add(idx)
            total['rounds']+=1
            total['retries']+=retry
            total['stress_retries']+=stress[-1]
            total['base_uploads']+=5
            total['extra_uploads']+=4*retry
            extra = sum(frame_reference(weights[:4]).values())
            total['base_selected_B']+=sum(frame_reference(weights).values())
            total['extra_selected_B']+=extra*retry
            total['stress_extra_selected_B']+=extra*stress[-1]
        check(seen and seen==set(product({s for s,_ in seen},range(2,max(t for _,t in seen)+1))),
              'Incomplete projection grid')
        out.append(dict(dataset=ds,**total))
    out.append(dict(dataset='All',**{k:sum(r[k] for r in out) for k in total}))
    for r in out:
        r['retry_pct']=100*r['retries']/r['rounds']
        r['upload_count_increase_pct']=100*r['extra_uploads']/r['base_uploads']
        r['selected_increase_pct']=100*r['extra_selected_B']/r['base_selected_B']
        r['stress_increase_pct']=100*r['stress_extra_selected_B']/r['base_selected_B']
    return out


def audit(micro_dir,sessions_dir,previous,out):
    times,layouts,paired = micro(micro_dir)
    results = dict(timings=times,layouts=layouts,proof_pairs=paired,lengths=list(length_table()))
    meta = dict(status='PASS',setup_trials=times[0]['n'],layout_trials=sum(x['trials'] for x in layouts))
    if sessions_dir:
        rounds,comparison = sessions(sessions_dir,previous)
        results.update(round_costs=rounds,round_pairs=comparison)
        meta.update(secure_rounds=len(rounds),secure_attempts=sum(r['attempts'] for r in rounds),
                    verified_key_rows=2*len(rounds),matched_coordinates=16*len(rounds),
                    checked_against_training=previous is not None)
    if previous:
        results['projection'] = projection(previous)
        meta['projected_rounds'] = results['projection'][-1]['rounds']
    if out.exists() and any((out/(key+'.csv')).exists() and key not in results
                            for key in ('round_pairs','round_costs','projection')):
        raise ValueError('Choose a new output directory for a partial audit')
    out.mkdir(exist_ok=True,parents=True)
    for name,items in results.items():
        save(out,name+'.csv',items)
    if previous:
        from fedfe.analysis.cost_report import write_report
        write_report(out,results,meta,config(sessions_dir,'sessions'))
    (out/'audit.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')
    print(meta)
    for r in layouts:
        print(r['mode'],r['proof_B'],'proof bytes,',round(r['gen_ms'],1),'ms generate,',
              round(r['verify_ms'],1),'ms verify')
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--micro',type=Path,default=RUNS/'cost_micro')
    ap.add_argument('--sessions',type=Path)
    ap.add_argument('--previous',type=Path)
    ap.add_argument('--out',type=Path,default=RUNS/'cost_summary')
    a = ap.parse_args()
    if a.previous and not a.sessions:
        ap.error('--previous requires --sessions')
    if a.out.resolve().is_relative_to(RESULTS.resolve()):
        ap.error("Choose an output directory outside results/ with --out")
    if a.out.resolve() in [d.resolve() for d in (a.micro,a.sessions,a.previous) if d]:
        ap.error('Keep summaries separate from raw measurements')
    audit(a.micro,a.sessions,a.previous,a.out)


if __name__=='__main__':
    main()
