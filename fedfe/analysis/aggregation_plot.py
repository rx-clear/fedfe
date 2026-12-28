"""Small standard-library SVG of matched component medians. No network estimates."""
from math import ceil, floor, log10


def render(pooled):
    medians = {(r["mode"], r["dim"]): r["median_ms"] for r in pooled if r["trials"]}
    items = ("NoEnc", "Masking", "BatchCrypt-packed", "Lepcat-packed",
             "DCR-MCFE-reference", "HybridAlpha-encoded")
    low = floor(log10(min(medians.values())))
    high = max(low+1, ceil(log10(max(medians.values()))))

    def x(value):
        return 248 + (log10(value)-low) * 512/(high-low)

    blue, rust, ink = "#006c99", "#b24511", "#153650"
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="480" viewBox="0 0 1040 480">',
             '<title>单机聚合组件每次成功更新的耗时中位数，单位毫秒</title>',
             '<rect width="1040" height="480" fill="#f8fafc"/>',
             f'<g font-family="sans-serif" font-size="15" fill="{ink}">']

    def label(left, top, content, extra=""):
        parts.append(f'<text x="{left}" y="{top}" {extra}>{content}</text>')

    label(26, 38, "每次成功更新的聚合耗时", 'font-size="24" font-weight="bold"')
    label(26, 66, "单机组件中位数（毫秒，对数轴）    每种维度 300 次更新    掉线率 20% 和 40% 合并")
    label(885, 100, "●  16 维", f'text-anchor="end" fill="{blue}" font-weight="bold"')
    label(1009, 100, "◆  160 维", f'text-anchor="end" fill="{rust}" font-weight="bold"')
    for exponent in range(low, high+1):
        left = x(10**exponent)
        parts.append(f'<path d="M{left:.1f} 110v298" stroke="#cedce6"/>')
        label(round(left, 1), 100, f"{10**exponent:g}", 'text-anchor="middle" fill="#496780"')
    for i, name in enumerate(items):
        y = 135+50*i
        label(26, y+5, name, 'font-weight="bold"')
        a, b = (medians[name, d] for d in (16, 160))
        l, r = x(a), x(b)
        parts.append(f'<path d="M{l:.1f} {y}H{r:.1f}" stroke="#96aebf" stroke-width="3"/>')
        parts.append(f'<circle cx="{l:.1f}" cy="{y}" r="7" fill="{blue}"/>')
        parts.append(f'<path d="M{r:.1f} {y-8}l8 8-8 8-8-8Z" fill="{rust}"/>')
        for px, v, color in ((885, a, blue), (1009, b, rust)):
            label(px, y+5, f"{v:,.3f}", f'text-anchor="end" fill="{color}" font-family="monospace"')
    label(26, 437, "HybridAlpha 仅核对编码结果。DCR-MCFE 为单独的参照，CryptoFE 原版未计时。")
    label(26, 461, "各组件的计算范围有差异。图中不含训练、网络和 FedFE 完整 TLS 会话。")
    return "\n".join([*parts, "</g></svg>", ""])
