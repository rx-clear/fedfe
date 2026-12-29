"""Build an offline Chinese report using only checked measurements."""
from pathlib import Path
from html import escape
import json
from string import Template


def table(body):
    return ''.join('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in r)+'</tr>' for r in body)


def options(items,selected):
    return ''.join('<option'+(' selected' if x==selected else '')+'>'+escape(str(x))+'</option>'
                   for x in items)


def render(cfg,meta,summary,rows):
    first,last = summary[0],summary[-1]
    sizes = [r['n'] for r in summary]
    raw = json.dumps(rows,separators=(',',':')).replace('<',r'\u003c')
    online = table((r['n'],r['accepted'],f"{r['sharing_s']:.2f}",f"{r['upload_s']:.2f}",
                    f"{r['server_accept_s']:.2f}",f"{r['recover_s']:.2f}",
                    f"{r['keycheck_s']:.2f}",f"{r['online_s']:.2f}") for r in summary)
    traffic = table((r['n'],f"{r['share_packets']:,}",f"{r['selected_up_B']:,}",
                     f"{r['selected_down_B']:,}",f"{r['selected_B']:,}",
                     f"{r['directory_digest_down_B']:,}",f"{r['digest_pct']:.2f}%") for r in summary)
    static = table((r['n'],f"{r['setup_ms']:.2f}",f"{r['registration_ms']:.2f}",
                    f"{r['offline_s']:.2f}",f"{r['proof_check_s']:.2f}",
                    f"{r['decode_s']:.2f}",f"{r['min_online_s']:.2f}–{r['max_online_s']:.2f}")
                   for r in summary)
    comparison = (f"从 {first['n']} 家增至 {last['n']} 家，人数变为原来的 "
                  f"{last['n']/first['n']:.1f} 倍，在线时间中位数变为 "
                  f"{last['online_s']/first['online_s']:.2f} 倍，统计的双向消息量变为 "
                  f"{last['selected_B']/first['selected_B']:.2f} 倍。") if len(sizes)>1 else (
                  f"本次仅选择 {first['n']} 家，未进行跨规模比较。")
    template = Template(Path(__file__).with_name('cohort_report.html').read_text(encoding='utf8'))
    return template.substitute(data=raw,online=online,traffic=traffic,static=static,compare=comparison,
                           sizes=options(sizes,sizes[-1]),tasks=options(cfg['datasets'],cfg['datasets'][0]),
                           trials=options(range(1,cfg['repeat']+1),1),
                           n=last['n'],good=last['n']-1,share=f"{last['digest_pct']:.2f}",
                           samples=first['sessions'],workers=cfg['workers'],sessions=meta['sessions'],
                           checked=meta['checked'],excluded=meta['excluded'],accepted=meta['accepted'],
                           retries=meta['attempts']-meta['sessions'],keys=meta['verified_key_rows'],
                           coords=meta['matched_coordinates'],datasets=escape('、'.join(cfg['datasets'])),
                           environment=escape(' · '.join((cfg['system'],cfg['machine'],cfg['cpu'],
                                               'Python '+cfg['python'],'py_ecc '+cfg['py_ecc']))))
