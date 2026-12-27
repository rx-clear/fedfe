"""Render checked training costs and recovery measurements without plotting dependencies."""
from xml.etree import ElementTree as ET


INK, MUTED, LINE = "#142E4B", "#455E76", "#DCE5EB"


def _chart(path, title, bottom):
    if path.suffix.lower() != ".svg":
        raise ValueError("Choose an .svg path")
    canvas = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="1240",
                        height=str(bottom + 58), viewBox=f"0 0 1240 {bottom + 58}",
                        style="font-family:'Noto Sans CJK SC','Microsoft YaHei',sans-serif")
    ET.SubElement(canvas, "title").text = title

    def rect(x, y, width, height, color):
        ET.SubElement(canvas, "rect", x=f"{x:.2f}", y=str(y), width=f"{width:.2f}",
                      height=str(height), fill=color)

    def text(x, y, value, size=16, color=INK, weight=400, anchor="start"):
        item = ET.SubElement(canvas, "text", x=str(x), y=str(y), fill=color,
                             **{"font-size": str(size), "font-weight": str(weight),
                                "text-anchor": anchor})
        item.text = str(value)

    rect(0, 0, 1240, bottom + 58, "white")
    return canvas, rect, text


def _write(canvas, path):
    ET.indent(canvas)
    with path.open("xb") as output:
        ET.ElementTree(canvas).write(output, encoding="utf-8")


def draw(rows, path):
    ink, muted, line = INK, MUTED, LINE
    colors = ("#007B73", "#4265B0", "#C3D0DC")
    bottom = 154 + len(rows) * 52
    canvas, rect, text = _chart(path, "各规模加密训练的整轮耗时、通信量和恢复开销", bottom)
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
    _write(canvas, path)


def draw_directory(rows, path):
    title = "按接收方分发目录能节省多少通信量"
    bottom = 154 + len(rows) * 48
    canvas, rect, text = _chart(path, title, bottom)
    text(30, 43, title, 28, weight=700)
    text(1205, 41, "FedFE    /    TLS 1.3", 19, MUTED, 700, "end")
    colors = ("#BBCDDE", "#087965", "#D67B23")
    for x, label, color in zip((30, 210, 400), ("其余阶段", "优化后准备阶段", "节省的通信量"), colors):
        rect(x, 74, 14, 14, color)
        text(x+22, 87, label, 16, MUTED)
    text(1205, 87, "每条横柱代表原模式整轮通信量的 100%", 16, MUTED, anchor="end")
    rect(30, 105, 1175, 1, LINE)
    text(30, 136, "客户端", 16, weight=700)
    text(128, 136, "验收后", 16, weight=700)
    text(295, 136, "整轮流量构成", 16, weight=700)
    for x, label in ((860, "原模式 (B)"), (983, "优化后 (B)"), (1095, "整轮降幅"), (1205, "准备降幅")):
        text(x, 136, label, 16, weight=700, anchor="end")
    cases = {"all_on": "全在线", "drop20": "20% 掉线", "repair": "仅 3 家在线并补发"}
    previous = None
    for i, row in enumerate(rows):
        y = 154 + 48*i
        if previous != row["clients"]:
            rect(30, y, 1175, 1, LINE)
        previous = row["clients"]
        text(30, y+30, str(previous) + " 家", 17, weight=600)
        text(128, y+30, cases[row["case"]], 16, MUTED)
        total = row["full_round_B"]
        x = 295
        parts = (total-row["full_preparation_B"], row["compact_preparation_B"], row["saved_B"])
        for value, color in zip(parts, colors, strict=True):
            width = value * 440 / total
            rect(x, y+14, width, 20, color)
            x += width
        text(860, y+30, f"{total:,}", 17, anchor="end")
        text(983, y+30, f"{row['compact_round_B']:,}", 17, anchor="end")
        text(1095, y+30, row["saved_pct"] + "%", 17, "#A84D00", 700, "end")
        text(1205, y+30, row["preparation_saved_pct"] + "%", 17, "#087965", 700, "end")
    rect(30, bottom, 1175, 1, LINE)
    text(30, bottom+35, "双向 TLS 字节数从模型下发计至聚合解密校验结束，不含握手。补发场景单独运行。", 16, MUTED)
    _write(canvas, path)


def draw_compute(rows, path):
    """Same time scale for all rows. Stage durations overlap and must not be stacked."""
    metrics = (
        ("round_ms", "整轮"), ("admission_ms", "发出上传请求至名单冻结"),
        ("client_crypto_mean_ms", "客户端生成与签名（均值）"),
        ("upload_ms", "收到全部上传所用时间"),
        ("verification_and_freeze_ms", "收齐上传后至冻结"),
        ("proof_active_ms", "范围证明验证活动时间"),
        ("proof_overlap_ms", "其中与上传重叠"),
        ("decryption_ms", "聚合解密"),
    )
    table = {r["metric"]: r for r in rows}
    modes = [("batch", "批量验收", "#4265AF"), ("pipeline", "流水线验收", "#00786C")]
    title = "加密训练的分阶段耗时"
    bottom = 148 + 52 * len(metrics)
    canvas, rect, text = _chart(path, title, bottom)
    text(30, 44, title, 28, weight=700)
    text(1205, 42, "FedFE    /    TLS 1.3", 19, MUTED, 700, "end")
    text(30, 84, f"每种流程 {rows[0]['pairs']} 次，排除预热。条形表示均值，右侧为均值 ± 样本标准差，单位为秒。", 17, MUTED)
    rect(30, 103, 1175, 1, LINE)
    text(30, 133, "计时范围", 16, weight=700)
    top = max(table[k][m + "_mean_ms"] for k, _ in metrics for m, _, _ in modes)
    for x, (_, name, color) in zip((844, 1049), modes, strict=True):
        rect(x, 119, 14, 14, color)
        text(x+23, 132, name, 16, color, 700)
    for i, (key, label) in enumerate(metrics):
        y = 148 + i * 52
        row = table[key]
        rect(30, y, 1175, 1, LINE)
        text(30, y+32, label, 17, weight=600 if i < 2 else 400)
        for j, (mode, _, color) in enumerate(modes):
            avg, sd = row[mode + "_mean_ms"], row[mode + "_sd_ms"]
            rect(278, y+11+j*17, 510 * avg/top, 13, color)
            text(994+205*j, y+32, f"{avg/1000:.2f} ± {sd/1000:.2f}", 18, color, 600, "end")
    rect(30, bottom, 1175, 1, LINE)
    text(30, bottom+36, "验证活动时间只计算至少一个进程在执行验证的时间。各项存在重叠，不可直接相加。", 16, MUTED)
    _write(canvas, path)
