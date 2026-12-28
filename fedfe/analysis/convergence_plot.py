"""Two views of the checked learning curves. Each panel uses its own accuracy scale."""
import math
from xml.etree import ElementTree as ET

from fedfe.analysis.convergence import METHODS, VISION
from fedfe.analysis.paper_tables import method_label
from fedfe.analysis.multiclient_plot import INK, MUTED, LINE, _chart, _write

COLORS = {"FedAvg": "#2C568B", "FedProx": "#B05113", "FedRep": "#7955AA", "Dynamic5": "#007567"}


def draw(summary, curves, pct, path):
    names = list(dict.fromkeys(r["dataset"] for r in summary))
    names.sort(key=lambda ds: ds not in VISION)
    rates = sorted({r["drop_pct"] for r in summary})
    n = summary[0]["attempts"]
    by_rate = pct is None
    title = (f"联系 {n} 次后，各掉线率下的准确率" if by_rate else
             f"训练前掉线概率为 {pct}% 时的学习曲线")
    bottom = 128 + 284 * math.ceil(len(names)/2)
    canvas, rect, text = _chart(path, title, bottom)
    text(31, 43, title, 28, INK, 700)
    text(1206, 42, f"明文模拟    /    5 家客户端    ·    {summary[0]['seeds']} 个种子", 18, MUTED, 600, "end")
    text(31, 87, "纵轴为准确率，各图刻度不同", 16, MUTED)
    text(1206, 87, "横轴为每家掉线概率" if by_rate else "横轴为累计联系次数，包含未更新的轮次",
         16, MUTED, anchor="end")

    def line(points, method):
        style = {"stroke-dasharray": "6 4"} if method == "FedProx" else {}
        ET.SubElement(canvas, "polyline", points=" ".join(f"{x:.2f},{y:.2f}" for x, y in points),
                      fill="none", stroke=COLORS[method], **{"stroke-width": "2.7",
                      "stroke-linejoin": "round", "stroke-linecap": "round"}, **style)

    for j, method in enumerate(METHODS):
        x = 309 + 134*j
        line([(x, 81), (x+32, 81)], method)
        text(x+40, 87, method_label(method), 16, COLORS[method], 600)
    rect(31, 111, 1175, 1, LINE)
    for i, ds in enumerate(names):
        left, top = 90 + (i % 2)*600, 179 + (i//2)*284
        series = {m: ([curves[ds, rate, m][-1] for rate in rates] if by_rate else curves[ds, pct, m])
                  for m in METHODS}
        values = [v for path_values in series.values() for v in path_values]
        lo = max(0, 5*math.floor((min(values)-1)/5))
        hi = min(100, 5*math.ceil((max(values)+1)/5))
        text(left-54, top-28, ds, 20, INK, 700)
        text(left+493, top-28, "测试集" if ds in VISION else "验证集", 15, MUTED, anchor="end")
        for k in range(3):
            y = top+81*k
            rect(left, y, 493, 1, LINE)
            text(left-10, y+5, f"{hi-k*(hi-lo)/2:g}%", 14, MUTED, anchor="end")
        xs = rates if by_rate else list(range(n+1))
        positions = [left + (v-xs[0])*493/max(1, xs[-1]-xs[0]) for v in xs]
        for j, (x, v) in enumerate(zip(positions, xs, strict=True)):
            if by_rate or j in (0, n) or j % math.ceil(n/5) == 0:
                text(x, top+185, f"{v}%" if by_rate else v, 14, MUTED, anchor="middle")
        for j, method in enumerate(METHODS):
            vals = series[method]
            points = [(x, top + 162*(hi-v)/(hi-lo)) for x, v in zip(positions, vals, strict=True)]
            line(points, method)
            if by_rate:
                for x, y in points:
                    ET.SubElement(canvas, "circle", cx=f"{x:.2f}", cy=f"{y:.2f}", r="2.8", fill=COLORS[method])
            text(left-52+133*j, top+219, f"{method_label(method)}  {vals[-1]:.1f}%",
                 14, COLORS[method], 600)
    rect(31, bottom, 1175, 1, LINE)
    label = f"{rates[-1]}% 掉线概率" if by_rate else f"第 {n} 次联系后"
    text(31, bottom+35, f"每个点是各种子在分配给本地客户端的样本上的准确率均值。图下数字对应{label}。", 16, MUTED)
    _write(canvas, path)
