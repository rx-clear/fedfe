"""Draw individual TLS observations, with a separate linear time scale per dataset."""
from math import ceil


def render(raw):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="668" viewBox="0 0 1080 668">',
             '<title>FedFE 新旧范围证明实现的配对 TLS 会话耗时</title>',
             '<rect width="1080" height="668" fill="#f7fafc"/>',
             '<g font-family="sans-serif" fill="#143047" font-size="16">']

    def label(x, y, text, style=""):
        parts.append(f'<text x="{x}" y="{y}" {style}>{text}</text>')

    colors = ("#1c5b94", "#168880", "#cf602a", "#becbd6")
    label(30, 39, "FedFE 完整 TLS 会话耗时", 'font-weight="bold" font-size="26"')
    label(30, 69, "每条代表 5 家全在线的一次实测，两个数据集分别使用独立的秒数刻度。")
    for i, name in enumerate(("等待客户端上传", "服务端验证范围证明", "聚合解密与解码", "其余阶段")):
        left = 30+i*252
        parts.append(f'<rect x="{left}" y="91" width="16" height="16" rx="2" fill="{colors[i]}"/>')
        label(left+25, 105, name)
    for j, dataset in enumerate(("BreastMNIST", "MNIST")):
        items = [r for r in raw if r["dataset"] == dataset]
        items.sort(key=lambda r: (r["iteration"], r["engine"]))
        top = (154, 494)[j]
        limit = 4*ceil(max(r["session_ms"] for r in items)/4000)
        label(30, top, dataset, 'font-weight="bold" font-size="20"')
        label(1020, top, "总计（秒）", 'text-anchor="end"')
        for tick in range(5):
            x = 212+tick*177
            label(x, top, str(tick*limit//4), 'text-anchor="middle" fill="#536d82"')
            bottom = top+12+len(items)*43+(len(items)//2-1)*10
            parts.append(f'<path d="M{x} {top+10}V{bottom}" stroke="#d6e0e8"/>')
        for i, row in enumerate(items):
            y = top+21+43*i+10*(i//2)
            label(30, y+18, f'第 {row["iteration"]} 组')
            label(108, y+18, row["engine"], 'font-weight="bold"')
            label(1020, y+18, f'{row["session_ms"]/1000:.2f}', 'text-anchor="end" font-weight="bold"')
            segments = [row[k] for k in ("upload_ms", "proof_verification_ms", "decryption_ms")]
            segments.append(row["session_ms"]-sum(segments))
            x = 212
            for ms, color in zip(segments, colors, strict=True):
                width = ms*708/(limit*1000)
                parts.append(f'<rect x="{x:.3f}" y="{y}" width="{width:.3f}" height="25" fill="{color}"/>')
                x += width
    label(30, 640, "上传等待包含客户端生成密文和证明的时间。各组重新建立会话，计时不含 TLS 握手。")
    return "\n".join([*parts, "</g></svg>", ""])
