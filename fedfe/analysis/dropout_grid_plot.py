"""Display completed recovery costs, separating stops from successful attempts."""
from xml.etree import ElementTree as ET

from fedfe.analysis.multiclient_plot import INK, LINE, MUTED, _chart, _write


def draw(rows, path):
    clients = sorted({r["clients"] for r in rows})
    bottom = 150 + 42 * len(rows) + 16 * len(clients)
    canvas, rect, text = _chart(path, "验收后掉线对恢复开销和模型更新的影响", bottom)
    green, blue, warning = "#007569", "#4167A0", "#9A4516"
    text(32, 43, "验收后掉线，剩余客户端能否完成恢复？", 28, weight=700)
    text(1205, 42, "FedFE    /    BreastMNIST", 18, MUTED, 600, "end")
    text(32, 82, "名单冻结后断开连接    ·    恢复门限为 3 家    ·    每组独立尝试 " +
         str(rows[0]["attempts"]) + " 次", 17, MUTED)
    text(1205, 82, "圆点为中位数，横线为最短至最长用时", 16, MUTED, anchor="end")
    rect(32, 104, 1173, 1, LINE)
    for x, label in ((74, "客户端"), (170, "掉线率"), (260, "在线"), (368, "成功 / 尝试"),
                     (631, "恢复耗时 (ms)"), (1020, "恢复双向 TLS 流量 (B)")):
        text(x, 136, label, 17, INK, 600, "middle")
    scale_ms = 283 / max(r["recovery_max_ms"] or 0 for r in rows)
    scale_bytes = 272 / max(r["recovery_tls_B"] or 0 for r in rows)
    top = 150
    for n in clients:
        group = [r for r in rows if r["clients"] == n]
        rect(32, top, 1173, 1, LINE)
        text(74, top + 21 * len(group) + 15, f"{n} 家", 21, INK, 700, "middle")
        for i, row in enumerate(group):
            y = top + 29 + 42 * i
            ok = row["commits"] > 0
            if not ok:
                rect(119, y-19, 1086, 38, "#FFF3E6")
            color = INK if ok else warning
            text(170, y+6, f"{row['dropout_pct']}%", 18, color, 500, "middle")
            text(260, y+6, row["online"], 18, color, 600, "middle")
            text(368, y+6, f"{row['commits']} / {row['attempts']}", 18, color, 600, "middle")
            if not ok:
                text(460, y+6, "低于恢复门限，未更新模型", 17, warning, 600)
                text(1200, y+6, f"停止通知阶段    {row['stop_median_ms']:.2f} ms    /    "
                     f"{row['stop_tls_B']:,} B", 17, warning, 500, "end")
                continue
            lo, mid, hi = (row[f"recovery_{field}_ms"] for field in ("min", "median", "max"))
            rect(460, y-6, mid*scale_ms, 12, green)
            rect(460+lo*scale_ms, y-1, (hi-lo)*scale_ms, 2, INK)
            for value in (lo, hi):
                rect(459+value*scale_ms, y-7, 2, 14, INK)
            ET.SubElement(canvas, "circle", cx=f"{460+mid*scale_ms:.2f}", cy=str(y), r="4",
                          fill="white", stroke=INK, **{"stroke-width": "2"})
            text(830, y+6, f"{mid:,.1f}", 17, INK, 500, "end")
            rect(855, y-6, row["recovery_tls_B"] * scale_bytes, 12, blue)
            text(1200, y+6, f"{row['recovery_tls_B']:,}", 17, INK, 500, "end")
        top += 16 + 42 * len(group)
    rect(32, bottom, 1173, 1, LINE)
    text(32, bottom+35, "计时从查询在线状态开始，至恢复完成或通知停止。停止记录单列。横条共用各列的零起点刻度。", 16, MUTED)
    _write(canvas, path)
