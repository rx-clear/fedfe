"""Render the observed TLS session durations without plotting dependencies."""
from math import ceil
from xml.sax.saxutils import escape


def render(summary):
    modes = [("py_ecc", "py_ecc 求和 · 串行配对", "#435984"),
             ("pyblst", "pyblst 求和 · 串行配对", "#218273"),
             ("pool", "pyblst 求和 · 4 进程配对", "#C76528")]
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="670" viewBox="0 0 1100 670" role="img">',
           '<title>FedFE 六数据集的完整会话耗时对照，单位为秒</title>',
           '<rect width="1100" height="670" fill="#F6F8FC"/>',
           '<g font-family="DejaVu Sans, Noto Sans CJK SC, sans-serif">']

    def text(x, y, label, size=15, color="#1D2F49", weight=400, anchor="start"):
        out.append(f'<text x="{x:.2f}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{escape(label)}</text>')

    text(36, 48, "FedFE   /   服务器聚合方式与完整会话耗时", 26, weight=700)
    text(36, 81, "5 家全在线   ·   TLS 1.3 本机回环   ·   固定 pyblst 范围证明与 5 个验收进程", 16, "#52637B")
    for i, (_, label, color) in enumerate(modes):
        x = 36 + i*335
        out.append(f'<rect x="{x}" y="106" width="20" height="14" rx="3" fill="{color}"/>')
        text(x+30, 119, label, 16, weight=600)
    for panel, dim in enumerate((16, 160)):
        x = 26 + 534*panel
        rows = [r for r in summary if r["dim"] == dim]
        step = 5 if dim == 16 else 30
        max_seconds = max(r[k+"_ms"] for r in rows for k, _, _ in modes)/1000
        tick = max(1, ceil(max_seconds/(4*step)))*step
        out.append(f'<rect x="{x}" y="146" width="514" height="452" fill="white" rx="14"/>')
        text(x+22, 181, f"{dim} 维", 21, weight=700)
        text(x+491, 181, "完整会话（秒）", 14, "#52637B", anchor="end")
        start = x+23
        for n in range(5):
            a = start+n*100
            text(a, 212, str(n*tick), 14, "#52637B", anchor="middle")
        for j, row in enumerate(rows):
            y = 239+121*j
            text(start, y, row["dataset"], 16, weight=700)
            for n in range(5):
                a = start+n*100
                out.append(f'<path d="M{a},{y+8}v76" stroke="#DEE4ED"/>')
            for i, (key, _, color) in enumerate(modes):
                seconds = row[key+"_ms"]/1000
                width = seconds/tick*100
                top = y+12+25*i
                out.append(f'<rect x="{start}" y="{top}" width="{width:.2f}" height="17" rx="2" fill="{color}"/>')
                text(start+width+7, top+14, f"{seconds:.2f}", 14, color, 600)
    text(36, 634, "两图横轴刻度不同。每个数据集每种配置测量 1 次，已排除预热、TCP 建连、TLS 握手与计时后复算。", 15, "#52637B")
    out.extend(["</g>", "</svg>"])
    return "\n".join(out)+"\n"
