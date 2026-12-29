"""Write a self-contained Chinese report from a complete paired cost audit."""
from html import escape
from pathlib import Path
from statistics import median
from string import Template
import json

LABELS = {'coord':'逐坐标','linear':'普通分块','joint':'联合分块'}


def table(rows):
    return ''.join('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)


def write_report(out,results,meta,env):
    timing = {(x['group'],x['metric']):x for x in results['timings']}
    def sec(mode,metric):
        t = timing[mode,metric]
        return '{:.2f}（{:.2f}–{:.2f}）'.format(*(t[k+'_ms']/1000 for k in ('median','min','max')))
    layouts = results['layouts']
    mode_table = table((LABELS[x['mode']],format(x['proof_B'],','),format(x['combined_B'],','),
                        sec(x['mode'],'generate'),sec(x['mode'],'verify')) for x in layouts)
    setup = table((title,scope,t['n'],format(t['median_ms'],'.2f'),
                   f"{t['min_ms']:.2f}–{t['max_ms']:.2f}")
                  for group,key,title,scope in [('once','setup','系统初始化','系统一次'),
                  ('once','registration','模拟身份注册','五家合计，一次'),
                  ('offline','slots','离线准备','五家合计，每次尝试')]
                  for t in [timing[group,key]])
    pairs = results['round_pairs']
    rows = results['round_costs']
    proof = layouts[-1]
    summary = results['projection'][-1]
    activity = table((x['dataset'] if x['dataset']!='All' else '合计',f"{x['retries']:,} / {x['rounds']:,}",
                      f"{x['retry_pct']:.2f}%",format(x['extra_uploads'],','),format(x['extra_selected_B'],','),
                      f"+{x['selected_increase_pct']:.2f}%") for x in results['projection'])
    details,selector = [],[]
    for ds in dict.fromkeys(x['dataset'] for x in pairs):
        group = [x for x in pairs if x['dataset']==ds]
        samples = [x for x in rows if x['dataset']==ds]
        def pick(arm,key):
            return median(x[key] for x in samples if x['arm']==arm)
        def mid(key):
            return median(x[key] for x in group)
        details.append((ds, f"{pick('original','final_scale')} → {pick('reviewed','final_scale')}",
                        f"{mid('original_ms')/1000:.2f}", f"{mid('reviewed_ms')/1000:.2f}",
                        f"{mid('delta_online_ms')/1000:+.2f}",
                        f"{mid('second_attempt_ms')/1000:.2f}" if mid('changed') else '无',
                        f"+{int(mid('delta_selected_B')):,}"))
        for g in group:
            selector.append(f'<option>{escape(ds)} · 第 {g["trial"]} 次</option>')
    no_retry = [x for x in pairs if not x['changed']]
    review_time = median(x['review_ms'] for x in rows if x['arm']=='reviewed' and x['attempts']==1)
    delta = median(x['delta_online_ms'] for x in no_retry)
    note = (f"VesselMNIST3D 没有重交，所计消息量不变。配对在线时间差的中位数为 {delta/1000:+.2f} 秒，"
            f"直接计量的复核和摘要生成中位数只有 {review_time:.2f} 毫秒。"
            "可以在下面对照两次生成和验收的时间，避免把全部差值归因于复核。")
    payload = json.dumps(rows,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    template = Template(Path(__file__).with_name('cost_report.html').read_text(encoding='utf8'))
    page = template.substitute(note=note,setup=setup,modes=mode_table,activity=activity,details=table(details),
                  options=''.join(selector),payload=payload,layout_trials=proof['trials'],
                  proof_pct=format(proof['proof_saving_pct'],'.2f'),
                  ct_pct=format(proof['combined_saving_pct'],'.2f'),
                  saved=format(layouts[0]['proof_B']-proof['proof_B'],','),
                  projected=format(summary['selected_increase_pct'],'.2f'),
                  stress=format(summary['stress_increase_pct'],'.2f'),n=meta['secure_rounds'],
                  attempts=meta['secure_attempts'],coords=meta['matched_coordinates'],
                  keyrows=meta['verified_key_rows'],pairs_per_set=len(pairs)//3,
                  env=escape(' · '.join((env['system'],env['machine'],'Python '+env['python'],
                                    'py_ecc '+env['py_ecc']))))
    (out/'report.html').write_text(page,encoding='utf8')
