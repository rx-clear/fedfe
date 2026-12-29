"""Offline verification with only the Python standard library. No secret material is logged."""
import csv,json,math,statistics as st,hashlib,random,argparse
from pathlib import Path
from fedfe.analysis.workspace import analysis_dir
from collections import defaultdict
from fedfe.paths import RESULTS, CONFIGS
from fedfe.crypto.ciphertext_sum import BACKENDS, STAGES
FX=json.loads((CONFIGS/'fixtures.json').read_text())
SCENARIOS=['all5','off1','off2','off1_gap1','off2_gap1','off2_gap3','silent1','off3','four','four_off1','four_off1_gap1','four_off2','clr1','clr3']
BASE={'off1':'all5','off2':'all5','off1_gap1':'off1','off2_gap1':'off2','off2_gap3':'off2',
      'silent1':'off1','four_off1':'four','four_off1_gap1':'four_off1','clr1':'off2','clr3':'off2'}
DESCRIPTIONS=dict(all5='全部在线',off1='断开1家',off2='断开2家',off1_gap1='断开1家，首发缺1包',
    off2_gap1='断开2家，首发缺1包',off2_gap3='断开2家，首发缺3包',silent1='1家静默至超时',
    off3='断开3家',four='4家全部在线',four_off1='4家中断开1家',four_off1_gap1='4家中断开1家，首发缺1包',
    four_off2='4家中断开2家',clr1='断开2家，送达后丢1包',clr3='断开2家，送达后丢3包')

def readable(data,contrasts):
    bycase={r['case']:r for r in contrasts}
    out=[]
    for a in data:
        ref=bycase.get(a['case'],{})
        out.append({'场景编号':a['case'],'故障设置':DESCRIPTIONS[a['case']],'验收家数':a['selected'],
            '验收后掉线家数':a['post_offline'],'占已验收人数比例':f"{a['offline_fraction']:.0%}",
            '在线家数':a['online'],'有效响应家数':a['responders'],'每次补发包数':a['resends'],
            '测试次数':a['n'],'成功恢复次数':a['completed_n'],'门限不足停止次数':a['n']-a['completed_n'],
            '计时终点':'恢复成功' if a['completed_n'] else '通知停止',
            '耗时中位数(ms)':a['recovery_median_ms'],'耗时P95(ms)':a['recovery_p95_ms'],
            '查询及判定中位数(ms)':a['status_median_ms'],'补发及复查中位数(ms)':a['check_median_ms'] if a['completed_n'] else '',
            '每次下行TLS(B)':a['recovery_down_B'],'每次上行TLS(B)':a['recovery_up_B'],
            '每次双向TLS(B)':a['recovery_tls_B'],'配对基线':ref.get('reference',''),
            '配对次数':ref.get('n_pairs',''),'恢复阶段额外字节(B)':a['paired_delta_tls_B'],
            '耗时配对增量中位数(ms)':a['paired_delta_ms'],
            '配对增量95%区间下限(ms)':ref.get('delta_recovery_ms_boot_low',''),
            '配对增量95%区间上限(ms)':ref.get('delta_recovery_ms_boot_high','')})
    return out
def check(x,msg):
    if not x:raise ValueError(msg)
def percentile(y,q):
    a=sorted(y);k=(len(a)-1)*q;i=int(k);j=min(len(a)-1,i+1)
    return a[i]+(k-i)*(a[j]-a[i])
def save(p,rows):
    if not rows:return
    with p.open('w',newline='',encoding='utf-8-sig') as f:
        # Old and new full sessions can coexist in one audit.
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        for r in rows:
            writer.writerow({k:round(v,6) if isinstance(v,float) else v for k,v in r.items()})
def read_sessions(path):
    records=[]
    with path.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            for k,v in list(row.items()):
                if v=='':continue
                if k.endswith('_ms'):row[k]=float(v)
                elif k.endswith('_B') or k.endswith('_frames') or k in ['verified_rows','verified_answers','resends','responders','iteration','order','post_offline','dim','selected','gap_count','online','coordinates_checked','max_abs_error','accepted_weight','reported_gaps','not_submitted']:
                    row[k]=int(v)
            records.append(row)
    return records


def check_sum_times(row, prefix=""):
    validation, weighting, total = (row[prefix+k] for k in STAGES[:3])
    check(all(isinstance(t, (int, float)) and math.isfinite(t) and t > 0 for t in (validation, weighting, total))
          and abs(validation+weighting-total) < 1e-5, "Ciphertext sum timing")


def check_sum_config(row, cfg):
    if "sum_backend" in cfg or "pairing_workers" in cfg:
        workers = cfg.get("pairing_workers", 1)
        check(type(workers) is int and 1 <= workers <= 5 and int(row.get("pairing_workers", 1)) == workers
              and row.get("sum_backend") == cfg.get("sum_backend", "py_ecc"), "Ciphertext backend mismatch")


def check_session(a, scenario, dim, weights, full, workers, extra_phases=()):
    """Shared TLS, recovery, roster and decryption checks for fixtures and live training."""
    m,d,g,s=scenario
    n=m-d
    ok=n>=3
    resends=max(3-(n-g),0) if ok else 0
    count=n-g+resends if ok else 0
    check(a['reported_gaps']==g==a['gap_count'] and a['resends']==resends and a['resent_inner_B']==188*resends,'Cache retransmit count')
    check(a['selected']==m and m>=4 and a['online']==n and a['post_offline']==d and a['not_submitted']==len(weights)-m,'Online sets')
    check(a['responders']==a['verified_answers']==count,'Response count')
    check(a['dim']==dim and a['recovered']==str(ok) and a['outcome']==('confirmed' if ok else 'below_threshold'),'Outcome')
    check(a['handshake_tls_B']>0 and a['tls_cipher'].startswith('TLS_'),'TLS connection')
    for part in ('recovery','status','check','release','preparation','submission',*extra_phases):
        check(a[part+'_tls_B']==sum(a[part+'_'+q+'_B'] for q in ['up','down']),'Direction totals')
        for side in ['up','down']:
            raw=a[f'{part}_{side}_B'];app=a[f'{part}_{side}_app_B'];num=a[f'{part}_{side}_frames']
            check(raw>=app+22*num>=0 and bool(raw)==bool(num),'TLS payload')
            if part in ['status','check','release']:
                check(raw==app+22*num,'Small frames do not match TLS overhead')
    for col in ['tls_B','up_B','down_B','up_app_B','down_app_B','up_frames','down_frames']:
        check(a['recovery_'+col]==sum(a[q+'_'+col] for q in ['status','check','release']),'R3 total')
    check(a['measured_phases_tls_B']==sum(a[q+'_tls_B'] for q in ['preparation','submission','recovery']),'Total')
    check(a['status_up_frames']==n and a['status_down_frames']==m and a['release_up_frames']==count,'Framing')
    check(a['release_up_B']==255*count,'Answer upload framing')
    check((a['release_ms']>0)==ok and (a['combine_ms']>0)==ok and (a['release_tls_B']>0)==ok,'Abort semantics')
    check(a['recovery_ms']>=a['status_ms']>0 and a['session_ms']>=a['recovery_ms'],'Time boundaries')
    check((not s or a['status_ms']>=a['cutoff_ms']*.99),'Deadline')
    if full and workers is not None:
        expected_ids=' '.join(map(str,range(1,m+1)))
        check(a['verify_workers']==str(workers) and
              a['proof_checked_ids']==a['proof_accepted_ids']==expected_ids,'Verified proof roster')
        overlap = a['dispatch_overlap_ms'] if 'training' in extra_phases and a.get('admission') == 'pipeline' else 0
        check(a['proof_order']==('serial' if workers==1 else 'parallel') and
              0<a['proof_verification_ms']-overlap<=a['verification_and_freeze_ms']<=a['session_ms'],
              'Proof verification timing')
    if "sum_backend" in a or "pairing_workers" in a or any(k in a for k in STAGES):
        check(full and a.get("sum_backend") in BACKENDS and all(k in a for k in STAGES) and 1 <= int(a.get("pairing_workers", 1)) <= 5,
              "Unexpected aggregation backend")
        if ok:
            check_sum_times(a)
            pairing, rest = a["pairing_ms"], a["remaining_open_ms"]
            check(pairing > 0 and rest >= 0 and a["session_ms"] >= a["decryption_ms"]
                  and abs(a["ct_sum_ms"] + pairing + rest - a["decryption_ms"]) < 1e-5, "Aggregate stage timing")
        else:
            check(all(a[key] == "" for key in STAGES), "Aggregation after a threshold stop")
    if full and ok:
        check(a['verified_rows']==2 and a['max_abs_error']==0 and a['coordinates_checked']==dim and a['accepted_weight']==sum(weights[:m]),'Full reference')
        check(a['ct_per_client_B']==48*dim and a['proof_per_client_B']==928*dim+96*math.ceil(dim/32),'Ciphertext or proof length')
        check(a['submission_up_B']>=m*(a['ct_per_client_B']+a['proof_per_client_B']),'Upload size')
    else:
        check(a['coordinates_checked']=='' and a['max_abs_error']=='','Unexpected decryption')


def collect(p):
    check((p/'finished.txt').is_file(),'Unfinished '+str(p))
    cfg=json.loads((p/'config.json').read_text())
    check(cfg['threshold']==3 and cfg['quorum']==4 and cfg['processes']==6,'Threshold or process count')
    check(cfg['transport']=='TLS1.3/TCP/127.0.0.1' and cfg['fixture_sha256']==hashlib.sha256((CONFIGS/'fixtures.json').read_bytes()).hexdigest(),'Inputs')
    workers=cfg.get('verify_workers',1)
    check(type(workers) is int and 1<=workers<=5 and (cfg['full'] or workers==1),'Verifier count')
    pair_workers=cfg.get('pairing_workers',1)
    check(type(pair_workers) is int and 1<=pair_workers<=5 and (cfg['full'] or pair_workers==1),'Pairing workers')
    if 'verify_workers' in cfg:
        check(cfg['max_processes']==6+(workers if workers>1 else 0)+(pair_workers if pair_workers>1 else 0),
              'Server pool capacity')
    records=read_sessions(p/'raw.csv')
    grid={(ds,c,r) for r in range(1-cfg['warmup'],1+cfg['repeat']) for ds in (cfg['datasets'] if r>0 else cfg['datasets'][:1]) for c in cfg['cases']}
    check(len(records)==len(grid) and {(a['dataset'],a['case'],a['iteration']) for a in records}==grid,'Case grid')
    for index,a in enumerate(records,1):
        check(a['order']==index and len(a['session_tag'])==24,'Session')
        fx=FX[a['dataset']]
        if cfg['full']:
            check_sum_config(a,cfg)
        check_session(a,cfg['cases_definition'][a['case']],fx['dim'],fx['w'],
                      cfg['full'],cfg.get('verify_workers'))
    return cfg,records

def compare_traffic(full):
    def key(a):
        # Keep a serial baseline separate from a parallel session on the same fixture.
        return (a['dataset'],a['iteration'],int(a.get('verify_workers',1)),
                a.get('sum_backend','py_ecc'),int(a.get('pairing_workers',1)))
    refs={key(a):a for a in full if a['case']=='off2'}
    out=[]
    for a in full:
        if a['case'] not in ('off2_gap1','off2_gap3','clr1','clr3'):continue
        b=refs.get(key(a))
        if b is None:continue
        check(a['verified_rows']==b['verified_rows']==2 and a['accepted_weight']==b['accepted_weight'],'Full control')
        missing=a['resends']
        lost=a['case'].startswith('clr')
        row=dict(dataset=a['dataset'],case=a['case'],reference=b['case'],iteration=a['iteration'],
                 fault='client_cache_loss' if lost else 'deferred_first_delivery',resends=missing,
                 measured_tls_B=a['measured_phases_tls_B'],reference_tls_B=b['measured_phases_tls_B'])
        for phase in ['preparation','submission','recovery','measured_phases']:
            k=phase+'_tls_B'
            row['delta_'+k]=a[k]-b[k]
        row['delta_config_label_B']=5*(len(a['case'])-len(b['case']))
        row['delta_excluding_label_B']=row['delta_measured_phases_tls_B']-row['delta_config_label_B']
        check(row['delta_submission_tls_B']==0 and row['delta_recovery_tls_B']==193*missing,'Resend framing')
        check(row['delta_excluding_label_B']==(193 if lost else 1)*missing,'Total framing')
        if lost:check(row['delta_preparation_tls_B']==row['delta_config_label_B']==0,'Full control: initial delivery')
        out.append(row)
    return out

def analyse(root,full_folders):
    cfg,records=collect(root/'recovery')
    samples=[r for r in records if r['iteration']>0]
    by=defaultdict(list)
    for r in samples:by[r['case']].append(r)
    output=[];contrasts=[];rng=random.Random(20261225)
    def summary(vals):
        med=st.median(vals)
        if len(vals)<2:return med,'',''
        boot=[st.median(rng.choices(vals,k=len(vals))) for _ in range(5000)]
        return med,percentile(boot,.025),percentile(boot,.975)
    for case in SCENARIOS:
        if not by[case]:continue
        part=by[case];x=part[0]
        keys=['selected','post_offline','online','reported_gaps','responders','resends','outcome','resent_inner_B',
              'recovery_down_B','recovery_up_B','recovery_tls_B','status_tls_B','check_tls_B','release_tls_B','recovery_down_frames','recovery_up_frames']
        for col in keys:check(len({r[col] for r in part})==1,'Inconsistent '+case+' '+col)
        row=dict(case=case,n=len(part),completed_n=sum(a['recovered']=='True' for a in part),
                 offline_fraction=x['post_offline']/x['selected'],**{k:x[k] for k in keys})
        for v in ['recovery_ms','status_ms','check_ms','release_ms','answer_checks_ms','combine_ms','server_cpu_ms','max_worker_check_ms','cache_check_cpu_ms']:
            vals=[a[v] for a in part]
            row[v[:-3]+'_median_ms']=st.median(vals);row[v[:-3]+'_p95_ms']=percentile(vals,.95)
        row['recovery_median_ms_success_only']=row['recovery_median_ms'] if x['outcome']=='confirmed' else ''
        row['baseline']=BASE.get(case,'')
        if case in BASE and by[BASE[case]]:
            refs={(r['dataset'],r['iteration']):r for r in by[BASE[case]]}
            q=dict(case=case,reference=BASE[case],n_pairs=len(part))
            for col in ['recovery_tls_B','recovery_down_B','recovery_up_B','recovery_ms','status_ms','check_ms','server_cpu_ms']:
                delta=[a[col]-refs[a['dataset'],a['iteration']][col] for a in part]
                if col.endswith('_B'):
                    check(len(set(delta))==1,'Byte delta')
                    q['delta_'+col]=delta[0]
                else:
                    center,low,high=summary(delta)
                    q['delta_'+col+'_median']=center
                    q['delta_'+col+'_boot_low']=low;q['delta_'+col+'_boot_high']=high
            row['paired_delta_tls_B']=q['delta_recovery_tls_B'];row['paired_delta_ms']=q['delta_recovery_ms_median']
            contrasts.append(q)
        else:
            row['paired_delta_tls_B']=row['paired_delta_ms']=''
        output.append(row)
    full=[]
    if full_folders is None:
        full_folders=['small','large']+(['cache'] if (root/'cache').is_dir() else [])
    for name in full_folders:
        params,obs=collect(root/name);check(params['full'],'Expected full path')
        records+=obs
        full.extend([r for r in obs if r['iteration']>0])
    check(len({q['session_tag'] for q in records})==len(records),'Duplicate session tag')
    save(root/'summary.csv',output)
    save(root/'FedFE_Recovery.csv',readable(output,contrasts))
    save(root/'paired.csv',contrasts)
    save(root/'full_sessions.csv',full)
    traffic=compare_traffic(full)
    save(root/'full_traffic.csv',traffic)
    audit=dict(status='PASS',recovery_trials=len(samples),warmup_excluded=sum(a['iteration']<=0 for a in records),
       full_traffic_pairs=len(traffic),
       below_threshold=sum(a['outcome']=='below_threshold' for a in samples),
       completed_recoveries=sum(a['outcome']=='confirmed' for a in samples),
       measured_retransmits=sum(a['resends'] for a in samples),full_runs=len(full),
       full_verified_coordinates=sum(a['coordinates_checked'] or 0 for a in full),
       full_verified_key_rows=sum(a['verified_rows'] or 0 for a in full),
       max_abs_decrypt_error=max([a['max_abs_error'] for a in full if a['max_abs_error']!=''],default=None))
    (root/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    for r in output:
        print(r['case'],r['n'],r['recovery_tls_B'],round(r['recovery_median_ms'],2),round(r['recovery_p95_ms'],2))
    print(audit)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory',nargs='?',type=Path,default=RESULTS/'recovery')
    ap.add_argument('--full-folders',nargs='*')
    a=ap.parse_args()
    with analysis_dir(a.directory, "recovery") as working:
        analyse(working,a.full_folders)

if __name__ == "__main__":
    main()
