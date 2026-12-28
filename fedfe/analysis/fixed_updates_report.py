"""Generate manuscript tables from audited fixed-update results."""
from fedfe.analysis.convergence import METHODS, VISION
from fedfe.analysis.paper_tables import FEDFE_LABEL, method_label


def report_markdown(tables):
    summary = tables["summary.csv"]
    target, n = summary[0]["target"], summary[0]["seeds"]
    methods = [method_label(m) for m in METHODS]
    names = sorted(dict.fromkeys(r["dataset"] for r in summary), key=lambda ds: ds not in VISION)
    rates = sorted({r["drop_pct"] for r in summary})
    stats = {(r["drop_pct"], r["dataset"], r["method"]): r for r in summary if r["endpoint"] == "updates"}
    diffs = {(r["drop_pct"], r["dataset"], r["metric"], r["reference"]): r
             for r in tables["paired.csv"] if r["contrast"] == "updates"}
    lines = [f"# 四种方法成功更新 {target} 次后的配对比较", "",
             f"每组有 {n} 个种子，每个种子下四种方法共用相同的训练分片、初始模型和在线名单。"
             "训练前至少四家在线才更新。FedFE (Ours) 使用动态范围检查，关闭客户端裁剪。全程采用明文模拟。",
             "", "表中准确率和宏平均 F1 以百分数表示，± 后为种子间样本标准差（百分点）。"
             "自然图像使用测试集，医学图像使用验证集。按汇总表保留的六位小数比较均值，最高值加粗。",
             "", "本地评估把各家在所分配样本上的预测合并后计分。完整集评估让每个模型分别预测全部样本，再取五家均值。"
             "两个口径分别衡量个性化表现和在统一分布上的表现。", ""]
    if n == 1:
        lines.append("仅有一个种子，省略标准差和置信区间。")
        lines.append("")

    def table(headers, rows):
        lines.append("| " + " | ".join(["数据集", *headers]) + " |")
        lines.append("|---|" + "---:|" * len(headers))
        for name, cells in zip(names, rows, strict=True):
            lines.append("| " + " | ".join([name, *cells]) + " |")
        lines.append("")

    for rate in rates:
        attempts = stats[rate, names[0], methods[0]]["mean_attempts"]
        lines.extend([f"## 每家训练前掉线概率 {rate}%", "",
                      f"完成 {target} 次更新平均需要联系 {attempts:g} 次。", ""])
        for title, metric in (("本地准确率", "accuracy"), ("完整集准确率", "common_accuracy"),
                              ("本地宏平均 F1", "macro_f1")):
            lines.extend([f"### {title}", ""])
            rows = []
            for ds in names:
                values = [stats[rate, ds, m] for m in methods]
                best = max(v[f"mean_{metric}_pct"] for v in values)
                row = []
                for v in values:
                    avg, sd = v[f"mean_{metric}_pct"], v[f"{metric}_sd_pp"]
                    cell = f"{avg:.2f} ± {sd:.2f}" if n > 1 else f"{avg:.2f}"
                    row.append(f"**{cell}**" if avg == best else cell)
                rows.append(row)
            table(methods, rows)
        lines.extend([f"### {FEDFE_LABEL} 与三种对照的本地准确率差值", "",
                      "各列为 FedFE 减去该方法的同种子配对差值，单位为百分点。正值表示 FedFE 的均值较高。"
                      "方括号中是探索性双侧 95% 配对 t 区间，未校正多重比较。", ""])
        gaps = []
        for ds in names:
            row = []
            for baseline in methods[:-1]:
                diff = diffs[rate, ds, "accuracy_pct", baseline]
                cell = f"{diff['delta_pp']:+.2f}"
                if n > 1:
                    cell += f" [{diff['ci95_low_pp']:+.2f}, {diff['ci95_high_pp']:+.2f}]"
                row.append(cell)
            gaps.append(row)
        table(methods[:-1], gaps)
        lines.extend(["### 平均累计模型载荷", "",
                      "单位为字节，含上下行模型和选档信息，不计在线探测、协议头、加密与恢复开销。", ""])
        table(methods, [[f"{stats[rate, ds, m]['mean_total_B']:,.1f}" for m in methods] for ds in names])
    return "\n".join(lines)
