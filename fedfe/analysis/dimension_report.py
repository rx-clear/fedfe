"""Render a fully offline and reproducible report for complete or subset runs."""
from html import escape
import json
from pathlib import Path
from string import Template


def render(cfg,counts,cells,records):
    dims = sorted(cfg['dims'])
    widths = sorted(cfg['widths'])
    default = 32 if 32 in widths else widths[-1]
    d = dims[-1]
    summary = {(z['d'],z['mode'],z['width']):z for z in cells}
    base = summary[d,'coord',1]
    linear = summary[d,'linear',default]
    joint = summary[d,'joint',default]
    fields = ('dataset','trial','d','mode','width','blocks','ct_B','proof_B','combined_B',
              'generate_s','verify_s','elapsed_s','cpu_s','hwm_increment_MiB','peak_rss_MiB')
    payload = dict(dims=dims,widths=widths,tasks=cfg['datasets'],w=default,
                   obs=[{k:r[k] for k in fields} for r in records])
    temp = Template(Path(__file__).with_name('dimension_report.html').read_text(encoding='utf8'))
    def options(seq,current=None):
        return ''.join('<option'+(' selected' if current==x else '')+'>'+escape(str(x))+'</option>' for x in seq)
    def line(dim):
        a,b,c = (summary[dim,m,1 if m=='coord' else default] for m in ('coord','linear','joint'))
        data = [dim,c['blocks'],f"{a['proof_B']:,}",f"{b['proof_B']:,}",f"{c['proof_B']:,}",
                f"{c['proof_saved_pct']:.2f}%",f"{c['combined_saved_pct']:.2f}%"]
        return '<tr>'+''.join(f'<td>{x}</td>' for x in data)+'</tr>'
    return temp.substitute(data=json.dumps(payload,separators=(',',':')).replace('<',r'\u003c'),
                     width=default,dim=d,grid=counts['layout_cells'],n=counts['verified'],
                     repeat=cfg['repeat'],datasets=escape('、'.join(cfg['datasets'])),
                     coord=format(counts['coordinates'],','),peak_dips=counts['hwm_nonmonotonic'],
                     base=format(base['proof_B'],','),joint=format(joint['proof_B'],','),
                     grouping=format(base['proof_B']-linear['proof_B'],','),
                     marginal=format(linear['proof_B']-joint['proof_B'],','),
                     saving=format(joint['proof_saved_pct'],'.2f'),
                     total_saving=format(joint['combined_saved_pct'],'.2f'),
                     saved_bytes=format(joint['saved_B'],','),workers=cfg['workers'],
                     width_options=options(widths,default),dim_options=options(dims,d),
                     task_options=options(cfg['datasets']),
                     table=''.join(line(dim) for dim in dims),
                     env=escape(' · '.join((cfg['system'],cfg['machine'],cfg['cpu'],
                                   'Python '+cfg['python'],'py_ecc '+cfg['py_ecc']))))
