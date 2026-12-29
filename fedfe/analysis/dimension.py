"""Recalculate the dimension benchmark tables and report without image downloads."""
import argparse
from collections import defaultdict
import csv
from itertools import product
import json
from pathlib import Path
from statistics import median

from experiments.dim_inputs import DIMS, TASKS, VECTORS, WIDTHS, fingerprint, sha_file
from fedfe.paths import RESULTS, CONFIGS, ROOT, RUNS
from fedfe.analysis.paper_versions import BLOCK

CLOCKS = ('generate_ns','verify_ns','generate_cpu_ns','verify_cpu_ns')
RSS = ('warm_hwm_B','after_generate_hwm_B','peak_rss_B')
MEASURES = ('generate_s','verify_s','elapsed_s','generate_cpu_s','verify_cpu_s','cpu_s',
            'cpu_per_coord_ms','peak_rss_MiB','hwm_increment_MiB')


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def validate_config(config):
    for key,allowed in [('datasets',TASKS),('dims',DIMS),('widths',WIDTHS)]:
        axis = config[key]
        require(isinstance(axis,list) and axis and len(axis)==len(set(axis)) and
                all(type(x) is type(allowed[0]) and x in allowed for x in axis),f'Invalid axis {key}')
    require(config['version']==1 and type(config['repeat']) is int and 1<=config['repeat']<=100
            and type(config['workers']) is int and 1<=config['workers']<=32,'Invalid run metadata')
    pinned = read(CONFIGS/'backend.json')['modules']['block_proof']['bundled_sha256']
    require(pinned == sha_file(ROOT/'fedfe/crypto/block_proof.py') and
            config['block_sha256'] in (pinned, BLOCK),
            'Proof backend mismatch')
    require(config['worker_sha256']==sha_file(ROOT/'experiments/dim_worker.py'),'Worker mismatch')
    require(config['vector_sha256']==sha_file(VECTORS),'Input file mismatch')


def inputs():
    fixtures = read(CONFIGS/'fixtures.json')
    out = {}
    for case in read(VECTORS):
        ds,d = case['dataset'],case['d']
        v = case['values']
        require((ds,d) not in out and (case['seed'],case['client'],case['step'])==(101,1,1)
                and case['scale'] in (64,128,256,512) and len(v)==d and
                all(type(x) is int and -31<=x<=31 for x in v),'Invalid public vector')
        if d==16:
            require(v==fixtures[ds]['q'][0] and case['scale']==fixtures[ds]['scale'],
                    '16-D reference mismatch')
        out[ds,d] = case['scale'],fingerprint(v)
    require(set(out)==set(product(TASKS,DIMS)),'Missing medical vector')
    return out


def lengths(d,mode,width):
    # Independent accounting from the serialized fields, not the backend's length().
    require(type(d) is int and d>0 and mode in ('coord','linear','joint') and
            type(width) is int and (width==1 if mode=='coord' else width in WIDTHS),'Bad layout')
    n = (d+width-1)//width
    scalar_count = 3 if mode=='joint' else 4
    return n,48*d,6*d*(48+32*scalar_count)+2*d*32+n*3*32


def check_sample(row,source):
    ds,d,mode,w = (row[k] for k in ('dataset','d','mode','width'))
    name = f"{ds} d={d} {mode}/{w} trial={row['trial']}"
    require(source[ds,d]==(row['scale'],row['input_sha256']),'Unexpected model input '+name)
    require(type(row['verified']) is int and row['verified']==1,'Verification failure '+name)
    require(all(type(row[k]) is int for k in ('blocks','ct_B','proof_B')) and
            (row['blocks'],row['ct_B'],row['proof_B'])==lengths(d,mode,w),'Length mismatch '+name)
    require(all(type(row[k]) is int and row[k]>0 for k in CLOCKS+RSS),'Missing measurement '+name)
    # The raw end-of-process VmHWM can read a page below an earlier sample
    # on the benchmark host. Keep all three readings and use their maximum.
    high = max(row[key] for key in RSS)
    dip = int(not (row['warm_hwm_B']<=row['after_generate_hwm_B']<=row['peak_rss_B']))
    cpu = row['generate_cpu_ns']+row['verify_cpu_ns']
    return dict(**row,combined_B=row['ct_B']+row['proof_B'],generate_s=row['generate_ns']/1e9,
                verify_s=row['verify_ns']/1e9,elapsed_s=(row['generate_ns']+row['verify_ns'])/1e9,
                generate_cpu_s=row['generate_cpu_ns']/1e9,verify_cpu_s=row['verify_cpu_ns']/1e9,
                cpu_s=cpu/1e9,cpu_per_coord_ms=cpu/(d*1e6),observed_peak_B=high,
                hwm_nonmonotonic=dip,peak_rss_MiB=high/2**20,
                hwm_increment_MiB=(high-row['warm_hwm_B'])/2**20)


def load_run(path,cfg):
    require((path/'FINISHED.txt').read_text(encoding='utf8').strip()=='complete','Incomplete run')
    source = inputs()
    layouts = [('coord',1)]+[(m,w) for m in ('linear','joint') for w in cfg['widths']]
    expected = set(product(range(1,cfg['repeat']+1),cfg['datasets'],cfg['dims'],layouts))
    files = sorted((path/'samples').glob('*.json'))
    require(len(files)==len(expected),'Missing or extra measurements')
    data = []
    for index,f in enumerate(files,1):
        r = read(f)
        key = (r['trial'],r['dataset'],r['d'],(r['mode'],r['width']))
        require(f.name==f'{index:05}.json' and r['index']==index and key in expected,
                f'Missing, reordered or duplicate measurement {f.name}')
        expected.remove(key)
        data.append(check_sample(r,source))
    require(not expected,'Incomplete measurement grid')
    return data


def paired(data):
    by_input = defaultdict(dict)
    for r in data:
        key = (r['dataset'],r['trial'],r['d'])
        by_input[key][r['mode'],r['width']] = r
    rows = []
    for (ds,trial,d),arms in by_input.items():
        base = arms['coord',1]
        for (mode,w),r in arms.items():
            if mode=='coord':
                continue
            ref = arms['linear',w]
            delta = base['proof_B']-r['proof_B']
            row = dict(dataset=ds,trial=trial,d=d,mode=mode,width=w,
                       grouping_saved_B=base['proof_B']-ref['proof_B'],
                       joint_saved_B=ref['proof_B']-r['proof_B'],saved_B=delta,
                       proof_saved_pct=100*delta/base['proof_B'],
                       combined_saved_pct=100*delta/base['combined_B'])
            for metric in ('generate_s','verify_s','elapsed_s','cpu_s','peak_rss_MiB'):
                row['delta_'+metric] = r[metric]-base[metric]
            rows.append(row)
    return rows


def summary(data):
    groups = defaultdict(list)
    for r in data:
        groups[r['d'],r['mode'],r['width']].append(r)
    rows = []
    for d,mode,w in sorted(groups,key=lambda k:(k[0],('coord','linear','joint').index(k[1]),k[2])):
        sample = groups[d,mode,w]
        r,base = sample[0],groups[d,'coord',1][0]
        delta = base['proof_B']-r['proof_B']
        row = dict(d=d,mode=mode,width=w,n=len(sample),blocks=r['blocks'],ct_B=r['ct_B'],
                   proof_B=r['proof_B'],combined_B=r['combined_B'],proof_B_per_coord=r['proof_B']/d,
                   saved_B=delta,proof_saved_pct=100*delta/base['proof_B'],
                   combined_saved_pct=100*delta/base['combined_B'])
        for metric in MEASURES:
            v = [s[metric] for s in sample]
            row[metric],row['min_'+metric],row['max_'+metric] = median(v),min(v),max(v)
        rows.append(row)
    return rows


def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit(path,out,replay=False,plot=False):
    cfg = read(path/'config.json')
    validate_config(cfg)
    data = load_run(path,cfg)
    if replay:
        from experiments.dim_inputs import regenerate
        require(regenerate()==read(VECTORS),'Medical vector replay mismatch')
        print('Image-based training input replay PASS')
    agg = summary(data)
    pairs = paired(data)
    counts = dict(status='PASS',verified=len(data),layout_cells=len(agg),
                  matched_nonbaseline_cases=len(pairs),coordinates=sum(r['d'] for r in data),
                  compared_16d=16 in cfg['dims'],workers=cfg['workers'],
                  hwm_nonmonotonic=sum(r['hwm_nonmonotonic'] for r in data))
    out.mkdir(exist_ok=True,parents=True)
    for filename,items in [('observations',data),('summary',agg),('paired',pairs)]:
        write_csv(out/(filename+'.csv'),items)
    from fedfe.analysis.dimension_report import render
    (out/'report.html').write_text(render(cfg,counts,agg,data),encoding='utf8')
    (out/'audit.json').write_text(json.dumps(counts,indent=2)+'\n',encoding='utf8')
    if plot:
        from fedfe.analysis.dimension_plot import figure
        figure(agg,out,32 if 32 in cfg['widths'] else max(cfg['widths']))
    print(counts)
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run',nargs='?',type=Path,default=RUNS/'dimension')
    ap.add_argument('--out',type=Path)
    ap.add_argument('--replay',action='store_true',help='Regenerate inputs from the three image datasets')
    ap.add_argument('--figure',action='store_true',help='Export SVG and 400 dpi PNG at width 32 if available')
    args = ap.parse_args()
    out = args.out or args.run/'summary'
    if out.resolve().is_relative_to(RESULTS.resolve()):
        ap.error("Choose an output directory outside results/ with --out")
    if out.resolve() in (args.run.resolve(),(args.run/'samples').resolve()):
        ap.error('Use a separate summary directory')
    audit(args.run,out,args.replay,args.figure)


if __name__=='__main__':
    main()
