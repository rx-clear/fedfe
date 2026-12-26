"""Render checked training costs and recovery measurements without plotting dependencies."""
from xml.etree import ElementTree as ET


def draw(rows, path):
    if path.suffix.lower() != ".svg":
        raise ValueError("Choose an .svg path")
    ink, muted, line = "#142E4B", "#455E76", "#DCE5EB"
    colors = ("#007B73", "#4265B0", "#C3D0DC")
    bottom = 154 + len(rows) * 52
    canvas = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="1240",
                        height=str(bottom + 58), viewBox=f"0 0 1240 {bottom + 58}",
                        style="font-family:'Noto Sans CJK SC','Microsoft YaHei',sans-serif")
    ET.SubElement(canvas, "title").text = "各规模加密训练的整轮耗时、通信量和恢复开销"

    def rect(x, y, width, height, color):
        ET.SubElement(canvas, "rect", x=f"{x:.2f}", y=str(y), width=f"{width:.2f}",
                      height=str(height), fill=color)

    def text(x, y, value, size=16, color=ink, weight=400, anchor="start"):
        item = ET.SubElement(canvas, "text", x=str(x), y=str(y), fill=color,
                             **{"font-size": str(size), "font-weight": str(weight),
                                "text-anchor": anchor})
        item.text = str(value)

    rect(0, 0, 1240, bottom + 58, "white")
    text(30, 42, "不同客户端规模下的加密训练开销", 28, weight=700)
    text(1205, 41, f"FedFE    /    {rows[0]['dataset']}", 19, muted, 700, "end")
    rect(30, 65, 1175, 1, line)
    text(30, 98, "轮次与在线情况", 18, weight=700)
    text(30, 131, "轮次", 15, muted)
    text(110, 131, "在线 / 验收", 15, muted)
    text(1010, 98, "其中，掉线恢复阶段", 18, weight=700)
    text(1095, 131, "耗时 (ms)", 15, muted, anchor="end")
    text(1205, 131, "通信量 (B)", 15, muted, anchor="end")
    for i, row in enumerate(rows):
        top = 154 + i * 52
        if i == 0 or rows[i-1]["clients"] != row["clients"]:
            rect(30, top, 1175, 1, line)
        text(30, top + 32, row["iteration"], 17, muted)
        text(110, top + 32, f"{row['online']} / {row['clients']}", 17, weight=600)
        text(1095, top + 32, f"{float(row['recovery_ms']):,.1f}", 17, anchor="end")
        text(1205, top + 32, f"{int(row['recovery_tls_B']):,}", 17, anchor="end")

    panels = (
        (225, "整轮耗时 (s)", "round_ms", "upload_ms", "verification_and_freeze_ms",
         ("生成与上传", "验收与冻结", "其余")),
        (620, "整轮双向通信量 (kB)", "round_tls_B", "preparation_tls_B", "submission_tls_B",
         ("准备", "提交与冻结", "其余")),
    )
    for x, title, total, first, second, labels in panels:
        text(x, 98, title, 18, weight=700)
        for j, label in enumerate(labels):
            rect(x + 120*j, 119, 13, 13, colors[j])
            text(x + 120*j + 19, 131, label, 15, muted)
        scale = 266 / max(float(r[total]) for r in rows)
        for i, row in enumerate(rows):
            a, b, value = (float(row[k]) for k in (first, second, total))
            y, offset = 154 + i * 52, x
            for part, color in zip((a, b, value - a - b), colors, strict=True):
                rect(offset, y + 15, part * scale, 22, color)
                offset += part * scale
            text(x + 350, y + 32, f"{value / 1000:,.2f}", 17, weight=600, anchor="end")
    rect(30, bottom, 1175, 1, line)
    text(30, bottom + 35, "各行代表一次完整会话。整轮从模型下发到解密校验，含恢复，不含建连与 TLS 握手。1 kB = 1,000 B。", 16, muted)
    ET.indent(canvas)
    with path.open("xb") as output:
        ET.ElementTree(canvas).write(output, encoding="utf-8")
