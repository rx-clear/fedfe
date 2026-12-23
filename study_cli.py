"""命令行参数集中校验。"""

import argparse
import math


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("需要正整数")
    return value


def nonnegative(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("需要非负有限数")
    return value


def positive(value):
    value = nonnegative(value)
    if value == 0:
        raise argparse.ArgumentTypeError("需要正数")
    return value


def sequence(converter):
    def parse(value):
        items = [converter(x.strip()) for x in value.split(",")]
        if len(items) != len(set(items)):
            raise argparse.ArgumentTypeError("列表中出现重复值")
        return items

    return parse


def register(tasks, seed_list, root):
    descriptions = {
        "fedavg": "全参与、全模型浮点 FedAvg",
        "compare": "FedAvg、FedProx、本地训练与方案消融",
        "robust": "分类矩阵增量取反、标签扰动、越界提交与正常对照",
        "sweep": "对比 IID 和多个 Dirichlet 浓度",
    }
    for command, description in descriptions.items():
        task = tasks.add_parser(command, help=description)
        task.add_argument("--out", default=str(root / "results"))
        task.add_argument("--dataset", choices=("WDBC", "Digits", "both"), default="both")
        task.add_argument("--rounds", type=positive_int, default=50)
        task.add_argument(
            "--seeds",
            type=seed_list,
            default="original",
            help="original 取 5 组，extra 取 30 组，或写 11,22",
        )
        task.add_argument(
            "--epochs", type=positive_int, default=3, help="FedAvg、FedProx 与本地训练的本地轮数"
        )
        task.add_argument("--batch-size", type=int, default=0, help="SGD 的批量，0 表示本地全批量")
        task.add_argument("--lr", type=positive, default=0.1, help="SGD 的学习率")
        if command in ("compare", "robust"):
            task.add_argument("--mu", type=nonnegative, default=0.1, help="FedProx 的近端系数")
        if command == "sweep":
            task.add_argument("--alphas", type=sequence(positive), default="0.3,0.5,1.0")
        else:
            task.add_argument("--split", choices=("iid", "non_iid"), default="non_iid")
            task.add_argument("--alpha", type=positive, default=0.5)
        if command == "robust":
            task.add_argument(
                "--bad-clients",
                type=sequence(positive_int),
                default="5",
                help="一到四个站点编号，例如 4,5",
            )
            task.add_argument("--attacks", type=sequence(str), default="overflow")
        task.add_argument("--full-pool", action="store_true", help="使用全部 80%% 训练池")
        task.add_argument("--no-plot", action="store_true")
    blocks = tasks.add_parser("blocks", help="逐坐标与多种分块布局的真实字节数及耗时")
    blocks.add_argument("--out", default=str(root / "results"))
    blocks.add_argument("--dataset", choices=("WDBC", "Digits", "both"), default="WDBC")
    blocks.add_argument("--widths", type=sequence(positive_int), default="4,8,16,32")
    blocks.add_argument("--repeat", type=positive_int, default=1)


def validate(args, cli):
    if hasattr(args, "batch_size") and args.batch_size < 0:
        cli.error("--batch-size 取零或正整数")
    if args.task in {"compare", "robust", "sweep"} and args.rounds < 2:
        cli.error("本对照需要至少两轮，异常从第二轮开始")
    if args.task == "robust":
        if len(args.bad_clients) > 4 or max(args.bad_clients) > 5:
            cli.error("站点编号范围为 1 至 5，至少保留一家正常站点")
        if set(args.attacks) - {"flip", "label", "overflow"}:
            cli.error("--attacks 支持 flip,label,overflow")
