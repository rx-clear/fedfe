"""Single-scale timing ranges for a checked worker grid."""
import math
from xml.etree import ElementTree as ET

from fedfe.analysis.multiclient_plot import INK, LINE, MUTED, _chart, _write


def draw(rows, path):
    accent, normal = "#00746B", "#4568A1"
    clients = sorted({int(r["clients"]) for r in rows})
    left, right = 212, 842
    bottom = 166 + 39 * len(rows) + 16 * len(clients)
    canvas, rect, text = _chart(path, "服务端批量验证耗时与串行加速比", bottom)
    text(32, 45, "多少个进程能更快验完同一批提交？", 28, weight=700)
    text(1208, 43, "FedFE    /    BreastMNIST", 18, MUTED, 600, "end")
    text(32, 84, f"每家提交 16 维更新    ·    每组重复 {rows[0]['repeats']} 次", 17, MUTED)
    rect(619, 72, 22, 11, accent)
    text(650, 84, "组内中位数最短", 16, MUTED)
    rect(824, 72, 22, 11, normal)
    text(855, 84, "其他配置", 16, MUTED)
    rect(979, 76, 46, 2, INK)
    for x in (979, 1023):
        rect(x, 71, 2, 12, INK)
    text(1036, 84, "最短至最长用时", 16, MUTED)
    rect(32, 104, 1176, 1, LINE)
    for x, label in ((72, "客户端"), (155, "进程"), (924, "中位数 (s)"),
                     (1053, "较串行加速"), (1174, "最快次数")):
        text(x, 139, label, 16, MUTED, anchor="middle")

    # All groups share a zero origin and an axis with four to six intervals.
    peak = max(float(r["max_ms"]) for r in rows) / 1000
    unit = 10 ** math.floor(math.log10(peak / 5))
    step = next(k * unit for k in (1, 2, 2.5, 5, 10) if k * unit >= peak / 6)
    ticks = math.ceil(peak / step)
    scale = (right - left) / (ticks * step * 1000)
    for j in range(ticks + 1):
        x = left + (right - left) * j / ticks
        text(x, 139, f"{step*j:g} s", 15, MUTED, anchor="middle")
        rect(x, 155, 1, bottom - 155, LINE)

    top = 155
    for n in clients:
        group = [r for r in rows if int(r["clients"]) == n]
        best = min(group, key=lambda r: (float(r["median_ms"]), int(r["workers"])))
        rect(32, top, 1176, 1, LINE)
        text(72, top + 15 + 19.5 * len(group), f"{n} 家", 20, INK, 700, "middle")
        for i, row in enumerate(group):
            y = top + 28 + 39 * i
            color, weight = (accent, 700) if row is best else (INK, 400)
            low, mid, high = [float(row[k]) for k in ("min_ms", "median_ms", "max_ms")]
            text(155, y + 6, row["workers"], 18, color, weight, "middle")
            rect(left, y - 6, mid * scale, 12, accent if row is best else normal)
            rect(left + low * scale, y - 1, (high - low) * scale, 2, INK)
            for v in (low, high):
                rect(left + v * scale - 1, y - 7, 2, 14, INK)
            ET.SubElement(canvas, "circle", cx=f"{left + mid * scale:.2f}", cy=str(y), r="4",
                          fill="white", stroke=INK, **{"stroke-width": "2"})
            speed = row["speedup_vs_serial"]
            text(924, y + 6, f"{mid/1000:.2f}", 17, color, weight, "middle")
            text(1053, y + 6, f"{float(speed):.2f}×" if speed != "" else "—", 17, color, weight, "middle")
            text(1174, y + 6, f"{row['wins']} / {row['repeats']}", 17, color, weight, "middle")
        top += 16 + 39 * len(group)
    rect(32, bottom, 1176, 1, LINE)
    text(32, bottom + 36, "只计预热后的服务端范围证明验证。各规模分别固定同一批输入，圆点为耗时中位数。", 16, MUTED)
    _write(canvas, path)
