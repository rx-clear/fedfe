"""读取固定方案的四项实验并核对，写入中文独立网页。"""

import argparse
from pathlib import Path
import csv
import json
from statistics import mean, stdev
from fedfe.core.output_data import save

from fedfe.paths import RESULTS, RUNS
SEEDS = list(range(101, 131))
DATA = ["WDBC", "Digits"]
MAIN = "personal_q"
CONTROL = "personal_unchecked"
LABEL = {
    "fedavg": "FedAvg",
    "fedprox": "FedProx",
    "local": "各自训练",
    "matched": "全局模型 · 同步长浮点",
    "global_q": "全局模型 · 量化与范围检查",
    "personal_float": "个性化 · 浮点",
    CONTROL: "个性化 · 只量化",
    MAIN: "个性化 · 量化与范围检查",
}


def require(value, msg):
    if not value:
        raise ValueError(msg)


def locate(root):
    tasks = {}
    for path in sorted(root.glob("*/config.json")):
        folder = path.parent
        if not (folder / "FINISHED.txt").exists():
            continue
        meta = json.loads(path.read_text(encoding="utf8"))
        if meta.get("profile") != "range_only_v1" or meta.get("direction_verification") is not False:
            continue
        a = meta["args"]
        task = a["task"]
        if task in ("compare", "robust"):
            if (
                a["dataset"],
                a["rounds"],
                a["seeds"],
                a["split"],
                a["alpha"],
                a["full_pool"],
                a["lr"],
                a["batch_size"],
                a["mu"],
                a["epochs"],
            ) != ("both", 50, SEEDS, "non_iid", 0.5, False, 0.1, 0, 0.1, 3):
                continue
            if task == "robust" and (a["bad_clients"] != [5] or a["attacks"] != ["overflow"]):
                continue
        elif task == "blocks":
            if (a["widths"], a["dataset"], a["repeat"]) != ([16], "WDBC", 3):
                continue
        elif task == "crypto":
            if (a["case"], a["seed"], a["split"], a["rounds"], a["dataset"]) != (
                "fault",
                11,
                "iid",
                2,
                "WDBC",
            ):
                continue
        else:
            continue
        tasks[task] = folder
    missing = set(["compare", "robust", "blocks", "crypto"]) - tasks.keys()
    require(not missing, "缺少固定参数的实验结果 " + str(sorted(missing)))
    return tasks


def read(folder, name):
    with (folder / name).open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def validate(p):
    alloc = {}
    for row in read(p["robust"], "allocation.csv"):
        alloc[row["dataset"], row["seed"], row["client"]] = int(row["n_train"])
    require(
        len(alloc) == 300
        and list(read(p["compare"], "allocation.csv")) == list(read(p["robust"], "allocation.csv")),
        "训练样本分配不一致",
    )
    clean = {}
    for task, size in (("compare", 480), ("robust", 600)):
        records = list(read(p[task], "runs.csv"))
        require(len(records) == size, "缺少训练记录")
        for r in records:
            require(
                r["status"] == "completed" and int(r["completed_rounds"]) == 50,
                "预设两种场景应达到 50 轮",
            )
            key = r["dataset"], r["seed"], r["method"]
            if r["scenario"] == "clean":
                if task == "compare":
                    require(key not in clean, "训练记录重复")
                    clean[key] = r["final_accuracy"], r["final_macro_f1"]
                else:
                    require(
                        clean[key] == (r["final_accuracy"], r["final_macro_f1"]),
                        "两项实验的正常组不匹配",
                    )
    require(
        all(clean[d, str(seed), MAIN] == clean[d, str(seed), CONTROL] for d in DATA for seed in SEEDS),
        "合法更新的数值结果应一致",
    )
    events = set()
    ctrl = {}
    for e in read(p["robust"], "rounds.csv"):
        d, s, r, m, case = e["dataset"], e["seed"], int(e["round"]), e["method"], e["scenario"]
        require((d, s, r, m, case) not in events and 1 <= r <= 50, "轮次重复或越界")
        events.add((d, s, r, m, case))
        attack = case == "overflow" and r >= 2
        reject = attack and m in (MAIN, "global_q")
        ids = "1 2 3 4" if reject else "1 2 3 4 5"
        require(
            e["abnormal_ids"] == ("5" if attack else "")
            and e["range_reject_ids"] == ("5" if reject else ""),
            "异常或拒绝名单错误",
        )
        require(
            e["committed"] == "1" and e["accepted_ids"] == e["included_ids"] == ids,
            "实际纳入名单不一致",
        )
        require(int(e["committed_weight"]) == sum(alloc[d, s, i] for i in ids.split()), "聚合分母错误")
        if case == "clean" and m in (MAIN, CONTROL):
            value = e["accuracy"], e["macro_f1"], e["control_sites_accuracy"]
            require(ctrl.setdefault((d, s, r), value) == value, "正常训练轨迹不同")
    require(len(events) == 30000 and len(ctrl) == 3000, "逐轮记录缺失")
    rounds = list(read(p["crypto"], "crypto_rounds.csv"))
    coords = list(read(p["crypto"], "crypto_coordinates.csv"))
    require(
        len(rounds) == 2 and rounds[0]["commit_digest"] == rounds[1]["parent_digest"], "加密轮次错误"
    )
    require(
        rounds[0]["accepted"] == "1 2 3 4 5"
        and rounds[1]["accepted"] == "1 2 3 4"
        and rounds[1]["responders"] == "1 2 3",
        "验收名单错误",
    )
    for r in rounds:
        weights = list(map(int, r["sample_weights"].split()))
        effective = list(map(int, r["effective_weights"].split()))
        expected = weights if r["round"] == "1" else weights[:4] + [0]
        require(
            len(weights) == 5
            and all(w > 0 for w in weights)
            and effective == expected
            and sum(effective) == int(r["weight_sum"])
            and r["key_rows_verified"] == "2",
            "密钥或有效权重错误",
        )
    require(
        len(coords) == 32
        and len({(v["round"], v["coordinate"]) for v in coords}) == 32
        and all(
            v["clear_integer"] == v["decrypted_integer"] and int(v["abs_error"]) == 0 for v in coords
        ),
        "解密核对失败",
    )
    trials = list(read(p["blocks"], "block_trials.csv"))
    require(
        len(trials) == 9
        and len({(e["mode"], e["trial"]) for e in trials}) == 9
        and all(e["verified"] == "True" for e in trials),
        "分块证明实验缺失",
    )
    return rounds


def analyze(p):
    raw = list(read(p["robust"], "runs.csv"))
    metrics = []
    for ds in DATA:
        for sc in ("clean", "overflow"):
            checked = {
                e["seed"]: e
                for e in raw
                if e["dataset"] == ds and e["scenario"] == sc and e["method"] == MAIN
            }
            control = {
                e["seed"]: e
                for e in raw
                if e["dataset"] == ds and e["scenario"] == sc and e["method"] == CONTROL
            }
            require(set(checked) == set(control) == set(map(str, SEEDS)), "配对有误")
            for field in ("final_accuracy", "final_control_sites_accuracy", "final_macro_f1"):
                pairs = [(float(e[field]), float(control[k][field])) for k, e in checked.items()]
                diff = [100 * (a - b) for a, b in pairs]
                metrics.append(
                    dict(
                        dataset=ds,
                        scenario=sc,
                        metric=field,
                        paired_n=len(diff),
                        checked_pct=mean(a for a, b in pairs) * 100,
                        unchecked_pct=mean(b for a, b in pairs) * 100,
                        delta_pp=mean(diff),
                        sd_delta_pp=stdev(diff),
                        higher=sum(x > 0 for x in diff),
                        equal=sum(x == 0 for x in diff),
                        lower=sum(x < 0 for x in diff),
                    )
                )
    return metrics


def table(headers, rows, highlight=()):
    head = "".join(f"<th>{c}</th>" for c in headers)
    body = ""
    for i, row in enumerate(rows):
        cls = " class='major'" if i in highlight else ""
        body += f"<tr{cls}>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>"
    return (
        f"<div class='scroll'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"
    )


def render(p, rounds, metrics):
    summary = list(read(p["robust"], "summary.csv"))
    compare = list(read(p["compare"], "summary.csv"))

    def s(d, case="clean", m=MAIN):
        return next(r for r in summary if (r["dataset"], r["scenario"], r["method"]) == (d, case, m))

    def pct(x):
        return "%.2f%%" % (100 * float(x))

    def reject(r):
        return f'{int(r["abnormal_rejected"]):,} / {int(r["abnormal_total"]):,}'

    stats = ""
    for d in DATA:
        a = s(d)
        b = s(d, "overflow")
        stats += f"""<div><div class="eyebrow">{d}　全员正常</div><b class="big">{pct(a["accuracy_mean"])}</b><span>末轮平均测试准确率</span><hr>正常和单家越界各完成 <strong>{b["completed"]}/30</strong> 次</div>"""
    stats += '<div><div class="eyebrow">实际加密 · WDBC</div><b class="big">32 / 32</b><span>解密坐标与明文加权和一致</span><hr>两轮最大绝对误差为 <strong>0</strong></div>'
    normal = table(
        ["数据集", "正常完成", "只量化", "增加范围检查", "宏平均 F1", "正常误拒 / 检查"],
        [
            [
                d,
                a["completed"] + "/30",
                pct(s(d, "clean", CONTROL)["accuracy_mean"]),
                pct(a["accuracy_mean"]),
                pct(a["macro_f1_mean"]),
                f'{int(a["normal_rejected"])} / {int(a["normal_total"]):,}',
            ]
            for d in DATA
            for a in [s(d)]
        ],
    )
    normal += "<p>30 组种子中，两套数据的两种设置每轮准确率与宏平均 F1 都相同。诚实客户端先把量化值裁剪到合法区间，所以这个结果检验的是实现的一致性。</p>"
    normal += "<details><summary>展开 8 种方法的正常训练结果</summary>"
    normal += table(
        ["模型", "WDBC 准确率 ± 标准差", "WDBC 宏 F1", "Digits 准确率 ± 标准差", "Digits 宏 F1"],
        [
            [LABEL[m]]
            + [
                (
                    f'{pct(v["accuracy_mean"])} ± {pct(v["accuracy_sd"])}'
                    if j == 0
                    else pct(v["macro_f1_mean"])
                )
                for d in DATA
                for v in compare
                if v["dataset"] == d and v["method"] == m
                for j in (0, 1)
            ]
            for m in LABEL
        ],
        [7],
    )
    normal += "<p>FedAvg 和 FedProx 与本方案共享的参数范围、训练步骤均不同。要判断范围检查本身的效果，优先比较最后两行。</p></details>"
    attacks = table(
        [
            "数据集",
            "提交处理",
            "越界拒绝 / 提交",
            "越界实际纳入",
            "完成",
            "5 家准确率",
            "1 至 4 家准确率",
        ],
        [
            [
                d,
                "检查范围" if m == MAIN else "只量化",
                reject(a),
                f'{int(a["abnormal_committed"]):,}',
                a["completed"] + "/30",
                pct(a["accuracy_mean"]),
                pct(a["control_sites_accuracy_mean"]),
            ]
            for d in DATA
            for m in [CONTROL, MAIN]
            for a in [s(d, "overflow", m)]
        ],
        [1, 3],
    )
    attacks += "<p>第 5 家从第 2 轮起把首个待发送整数改成 32。每个数据集共 30 × 49 次越界提交。检查组剔除该客户端，按 1 至 4 家的样本数重新计算分母。未检查组接收全部 5 家的提交。两个准确率列分别按指定客户端的测试样本合并计算。第 5 家连续被拒后，其个性化特征层和偏置停留在首轮，共享分类矩阵仍随全局聚合更新。全体 5 家的准确率包含这部分测试样本。要了解其余客户端的表现，请看最后一列。</p>"
    attacks += "<h3>越界场景下，保留的 4 家表现如何？</h3>"
    attacks += table(
        ["数据集", "检查范围", "只量化", "配对差值", "提高 / 持平 / 降低"],
        [
            [
                e["dataset"],
                f'{e["checked_pct"]:.2f}%',
                f'{e["unchecked_pct"]:.2f}%',
                f'{e["delta_pp"]:+.2f} 个百分点',
                f'{e["higher"]} / {e["equal"]} / {e["lower"]}',
            ]
            for e in metrics
            if e["scenario"] == "overflow" and e["metric"] == "final_control_sites_accuracy"
        ],
    )
    attacks += "<p>同一个种子下，用检查组减去只量化组。每组 30 个种子来自同一批数据的重复划分。验收成功和模型准确率是两个指标，剔除一方也会改变训练数据的分布。</p>"
    crypto = table(
        ["轮次", "通过验收的客户端", "恢复响应者", "实际权重向量", "分母", "验钥行数", "匹配坐标"],
        [
            [
                r["round"],
                r["accepted"],
                r["responders"],
                r["effective_weights"],
                r["weight_sum"],
                r["key_rows_verified"],
                r["equal_coordinates"] + "/16",
            ]
            for r in rounds
        ],
        [1],
    )
    crypto += "<p>第二轮由第 5 家在签名前修改分块证明的最后一位。其签名和密钥份额校验通过，分块证明校验失败。第 4 家入选后离线，仍保留原权重。1、2、3 号完成门限恢复，双行功能密钥校验通过。</p>"
    crypto += '<div class="call"><b>两种故障分开测试</b>　上表使用真实群运算处理错误证明。前面的 50 轮训练使用明文数值模拟检查越界坐标。两组实验分别回答提交是否合法、验收名单能否正确落到最终聚合结果。</div>'
    modes = {"coord": "逐坐标", "linear": "合并密钥关系", "joint": "联合分块"}
    blocks = table(
        ["证明编码", "密文字节", "分块证明字节", "合计字节", "证明相对逐坐标减少", "次数"],
        [
            [
                modes[e["mode"]],
                e["ciphertext_bytes"],
                f'{int(e["proof_bytes"]):,}',
                f'{int(e["ciphertext_bytes"])+int(e["proof_bytes"]):,}',
                f'{float(e["saving_vs_coord_pct"]):.2f}%',
                e["repeats"],
            ]
            for e in read(p["blocks"], "block_summary.csv")
        ],
        [2],
    )
    blocks += "<p>只统计本项目的三种编码。16 维共享更新来自 WDBC 的第 2 轮第 1 家客户端。计量不含签名、密钥份额、名单或网络传输，也没有与外部论文的实现做速度或通信比较。</p>"
    text = Path(__file__).with_name("template.html").read_text(encoding="utf8")
    for k, v in dict(stats=stats, normal=normal, attack=attacks, crypto=crypto, blocks=blocks).items():
        text = text.replace("{{" + k + "}}", v)
    return text


def generate(root, output=None):
    p = locate(root)
    history = validate(p)
    metrics = analyze(p)
    destination = output or root
    path = destination / "analysis"
    path.mkdir(parents=True, exist_ok=True)
    save(path, "paired_range.csv", metrics)
    audit = dict(
        sources={k: v.name for k, v in p.items()},
        direction_verification=False,
        checked_round_records=30000,
        matched_clean_pairs=3000,
        crypto_coordinates=32,
        verified_block_trials=9,
    )
    (path / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf8")
    doc = destination / "report.html"
    doc.write_text(render(p, history, metrics), encoding="utf8")
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RESULTS / "legacy")
    parser.add_argument("--out", type=Path, help="Report output directory")
    args = parser.parse_args()
    if args.out is None and args.root.resolve().is_relative_to(RESULTS.resolve()):
        args.out = RUNS / "report"
    print(generate(args.root, args.out))

if __name__ == "__main__":
    main()
