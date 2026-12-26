"""Standalone SVG. All numbers come from the checked scaling summary."""
import math
from xml.etree import ElementTree as ET


def draw(cfg, rows, path):
    if path.suffix.lower() != ".svg":
        raise ValueError("Choose an .svg path")
    axes = ("workers", "clients", "dimension")
    base = (cfg["workers"][0], cfg["clients"][0], cfg["dimensions"][0])
    panels = [
        ("验证进程数", f"{base[1]} 份提交，{base[2]} 维", "#2960b8"),
        ("提交数量", f"{base[0]} 个验证进程，{base[2]} 维", "#00796f"),
        ("每份提交的维度", f"{base[0]} 个验证进程，{base[1]} 份提交", "#b94b1b"),
    ]
    count = max(len(cfg[k]) for k in ("workers", "clients", "dimensions"))
    bottom = 162 + max(4, count) * 55
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="1260",
                     height=str(bottom + 86), viewBox=f"0 0 1260 {bottom + 86}",
                     style="font-family:'Noto Sans CJK SC','Microsoft YaHei',sans-serif")
    ET.SubElement(svg, "title").text = "FedFE 服务端范围证明验证耗时，单位为秒"
    ET.SubElement(svg, "rect", width="100%", height="100%", fill="#ffffff")
    ink, muted = "#162e49", "#4b6176"

    def text(x, y, value, size=16, color=ink, weight=400, anchor="start"):
        el = ET.SubElement(svg, "text", x=str(x), y=str(y), fill=color,
                           **{"font-size": str(size), "font-weight": str(weight),
                              "text-anchor": anchor})
        el.text = str(value)

    def line(x1, y1, x2, y2, color, width=1):
        ET.SubElement(svg, "line", x1=str(x1), y1=str(y1), x2=str(x2), y2=str(y2),
                      stroke=color, **{"stroke-width": str(width)})

    text(34, 43, "服务端范围证明验证耗时", 28, weight=700)
    text(34, 76, f"每组 {cfg['repeat']} 次，横条为中位数，细线为最小值至最大值。各图横轴独立，单位为秒。", 17, muted)
    text(1224, 43, f"FedFE   /   {cfg['dataset']}", 19, muted, 700, "end")
    line(34, 95, 1224, 95, "#cedbe5")
    for j, (title, subtitle, color) in enumerate(panels):
        axis = axes[j]
        subset = [r for r in rows if all(int(r[k]) == base[i]
                  for i, k in enumerate(axes) if i != j)]
        subset.sort(key=lambda r: int(r[axis]))
        x = 76 + j * 410
        text(x - 42, 125, title, 20, color, 700)
        text(x - 42, 150, subtitle, 15, muted)
        top = max(float(r["max_ms"]) for r in subset) / 1000
        unit = 10 ** math.floor(math.log10(top / 4))
        tick = next(v * unit for v in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if 4 * v * unit >= top)
        scale = 270 / (4000 * tick)
        for k in range(5):
            pos = x + k * 67.5
            line(pos, 173, pos, bottom, "#dce6ed" if k else "#a3b7c6")
            text(pos, bottom + 23, f"{k * tick:g}", 14, muted, anchor="middle")
        for i, row in enumerate(subset):
            y = round(173 + (i + 0.5) * (bottom - 173) / len(subset))
            lo, mid, hi = (float(row[f"{stat}_ms"]) for stat in ("min", "median", "max"))
            text(x - 12, y + 6, row[axis], 17, weight=600, anchor="end")
            ET.SubElement(svg, "rect", x=str(x), y=str(y - 11), width=f"{mid * scale:.2f}",
                          height="22", fill=color, opacity=".78")
            left, right = round(x + lo * scale, 2), round(x + hi * scale, 2)
            line(left, y, right, y, ink, 2)
            for pos in (left, right):
                line(pos, y - 5, pos, y + 5, ink, 2)
            text(x + 327, y + 6, f"{mid/1000:.2f}", 16, ink, 600, "end")
    text(34, bottom + 64, "同批输入重复验证，进程池已预热。计时仅覆盖证明验证与任务分派、结果回收。", 15, muted)
    ET.indent(svg)
    with path.open("xb") as output:
        ET.ElementTree(svg).write(output, encoding="utf-8")
