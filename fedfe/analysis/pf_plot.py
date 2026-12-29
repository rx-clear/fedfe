"""Dependency-free rendering of the measured PF path and public validation trace."""
from math import ceil
from xml.sax.saxutils import escape


def render(summary, trace):
    ink, muted, teal, blue = "#162F48", "#536A80", "#007C70", "#3658A8"
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="665" viewBox="0 0 1100 665" role="img">',
           '<title>PF-FedFE 模拟聚合耗时和 BreastMNIST 验证轨迹</title>',
           '<rect width="1100" height="665" fill="#F1F5F8"/>',
           '<g font-family="DejaVu Sans, Noto Sans CJK SC, sans-serif">']

    def text(x, y, label, size=15, color=ink, weight=400, anchor="start"):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'font-weight="{weight}" fill="{color}">{escape(label)}</text>')

    def line(x, y, w):
        out.append(f'<path d="M{x},{y}h{w}" stroke="#DCE5EB"/>')

    text(32, 42, "PF-FedFE   /   无配对聚合原型", 26, weight=700)
    text(32, 74, "五家已提交   ·   单进程模拟各方   ·   本地检查整数范围   ·   不含 TLS、密文范围证明和双行验钥", 16, muted)
    out.append('<rect x="22" y="96" width="1056" height="261" rx="12" fill="white"/>')
    text(44, 130, "从量化输入到整数和", 19, weight=700)
    text(1052, 130, "各维度每个场景 9 次，耗时中位数（毫秒）", 15, muted, anchor="end")
    rows = {(r["case"], r["dim"]): r for r in summary if r["method"] == "PF-FedFE"}
    cases = [("online", "全在线"), ("off1", "掉线 1 家"), ("off2", "掉线 2 家"), ("repair", "掉线 2 家并补发")]
    max_ms = max(rows[case, d]["median_ms"] for case, _ in cases for d in (16, 160))
    cap = max(1, ceil(max_ms/100))*100
    for x, dim, color in ((226, 16, teal), (659, 160, blue)):
        text(x, 162, f"{dim} 维", 16, color, 700)
        for j, (case, label) in enumerate(cases):
            y = 177+41*j
            if dim == 16:
                text(44, y+17, label, 15)
            ms = rows[case, dim]["median_ms"]
            width = 302*ms/cap
            out.append(f'<rect x="{x}" y="{y}" width="302" height="21" fill="#EDF2F6" rx="3"/>')
            out.append(f'<rect x="{x}" y="{y}" width="{width:.2f}" height="21" fill="{color}" rx="3"/>')
            text(x+377, y+17, f"{ms:.2f}", 15, color, 700, "end")
    out.append('<rect x="22" y="375" width="1056" height="223" rx="12" fill="white"/>')
    text(44, 411, "BreastMNIST   /   连续 50 次成功更新", 19, weight=700)
    text(1052, 410, "每轮共享模型哈希与独立明文参考一致", 15, muted, anchor="end")
    for x, field, color, title in ((44, "accuracy", teal, "验证准确率"), (574, "macro_f1", blue, "宏平均 F1")):
        values = [100*float(r[field]) for r in trace]
        lo = int(min(values))-1
        hi = ceil(max(values))+1
        text(x, 445, title, 15, color, 700)
        text(x+467, 445, f"第 50 轮   {values[-1]:.2f}%", 15, color, 700, "end")
        for y, tick in ((464, hi), (551, lo)):
            text(x, y+5, f"{tick}%", 13, muted)
            line(x+46, y, 420)
        points = " ".join(f"{x+46+420*i/49:.2f},{551-87*(v-lo)/(hi-lo):.2f}" for i, v in enumerate(values))
        out.append(f'<polyline points="{points}" stroke="{color}" stroke-width="2.6" fill="none" stroke-linejoin="round"/>')
        for tick in (1, 10, 20, 30, 40, 50):
            text(round(x+46+420*(tick-1)/49), 578, str(tick), 13, muted, anchor="middle")
    text(32, 633, "上图仅含成功聚合。只剩两家在线的 18 次尝试均按门限停止。下图为单一种子的验证结果，横轴为更新轮次。", 15, muted)
    out.extend(["</g>", "</svg>"])
    return "\n".join(out)+"\n"
