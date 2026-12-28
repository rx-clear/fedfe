"""Render paired changes when the budget counts updates instead of contacts."""
import math
from xml.etree import ElementTree as ET

from fedfe.analysis.convergence import METHODS, VISION
from fedfe.analysis.convergence_plot import COLORS
from fedfe.analysis.multiclient_plot import INK, MUTED, LINE, _chart, _write
from fedfe.analysis.paper_tables import method_label


def draw(tables, path):
    summary = tables["summary.csv"]
    names = sorted(dict.fromkeys(r["dataset"] for r in summary), key=lambda ds: ds not in VISION)
    rates = sorted({r["drop_pct"] for r in summary})
    changes = {(r["dataset"], r["method"], r["drop_pct"]): r for r in tables["paired.csv"]
               if r["metric"] == "accuracy_pct" and r["contrast"] == "updates_minus_contacts"}
    means = {(r["dataset"], r["method"], r["drop_pct"], r["endpoint"]): r["mean_accuracy_pct"]
             for r in summary}
    limits = [r[k] for r in changes.values() for k in ("ci95_low_pp", "delta_pp", "ci95_high_pp")
              if r[k] != ""]
    step = max(1, math.ceil((max(0, max(limits)) - min(0, min(limits))) / 5))
    lo = min(-step, math.floor(min(limits)/step)*step)
    hi = max(step, math.ceil(max(limits)/step)*step)
    budget, n = summary[0]["target"], summary[0]["seeds"]
    title = f"从联系 {budget} 次到成功更新 {budget} 次，准确率怎样变化？"
    block = 93 + 128 * len(names)
    bottom = 105 + block * math.ceil(len(rates)/2)
    canvas, rect, text = _chart(path, title, bottom)
    text(30, 44, title, 27, INK, 700)
    text(1207, 43, f"明文模拟   /   5 家客户端   ·   {n} 个种子", 17, MUTED, 600, "end")
    legend = "横线表示配对差值的 95% 置信区间。" if n > 1 else "单个种子不计算置信区间。"
    text(30, 81, "箭头两侧是本地评估准确率（%）。圆点表示补足更新后的变化（百分点），竖线标出零点。" + legend,
         16, MUTED)
    for offset in range(0, len(rates), 2):
        top = 105 + block * (offset // 2)
        pair = rates[offset:offset+2]
        width = 900 / len(pair)
        rect(30, top, 1180, 1, LINE)
        text(30, top+57, "数据集", 16, MUTED, 600)
        text(185, top+57, "方法", 16, MUTED, 600)
        for i, ds in enumerate(names):
            y = top + 74 + 128*i
            rect(30, y, 1180, 1, LINE)
            text(30, y+31, ds, 16, INK, 700)
            text(30, y+58, "测试集" if ds in VISION else "验证集", 14, MUTED)
            for j, method in enumerate(METHODS):
                text(185, y+27+28*j, method_label(method), 16, COLORS[method], 600)
        for col, rate in enumerate(pair):
            x = 310 + width*col

            def scale(value):
                return x+204 + (width-228)*(value-lo)/(hi-lo)

            contacts = next(r["mean_attempts"] for r in summary
                            if r["drop_pct"] == rate and r["endpoint"] == "updates")
            text(x, top+30, f"{rate}% 掉线    ·    平均联系 {contacts:.1f} 次", 18, INK, 700)
            text(x, top+57, "准确率", 15, MUTED, 600)
            text(x+167, top+57, "变化", 15, MUTED, 600, "end")
            for k in range(lo, hi+1, step):
                text(scale(k), top+57, k, 14, MUTED, anchor="middle")
                rect(scale(k), top+73, 1.6 if k == 0 else 1, 128*len(names), MUTED if k == 0 else LINE)
            for i, ds in enumerate(names):
                for j, method in enumerate(METHODS):
                    key = ds, method_label(method), rate
                    r = changes[key]
                    color = COLORS[method]
                    y = top+95+128*i+28*j
                    a, b = means[*key, "contacts"], means[*key, "updates"]
                    text(x, y+6, f"{a:.2f} → {b:.2f}", 15, INK)
                    text(x+167, y+6, f"{r['delta_pp']:+.2f}", 15, color, 600, "end")
                    if n > 1:
                        start, end = scale(r["ci95_low_pp"]), scale(r["ci95_high_pp"])
                        rect(start, y-1.5, end-start, 3, color)
                        for point in (start, end):
                            rect(point-1, y-5, 2, 10, color)
                    ET.SubElement(canvas, "circle", cx=f"{scale(r['delta_pp']):.2f}", cy=str(y), r="5",
                                  fill=color, stroke="white", **{"stroke-width": "1"})
    rect(30, bottom, 1180, 1, LINE)
    text(30, bottom+35, "同一种子下四种方法使用相同的在线名单。训练前至少四家在线才更新，等待不会改变模型。", 16, MUTED)
    _write(canvas, path)
