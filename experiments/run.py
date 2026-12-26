"""只做范围验证的实验入口。默认异常组仅改变一个量化坐标。"""

import argparse
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
from fedfe.core.output_data import new_folder
from experiments import study_cli

from fedfe.paths import RUNS


def seed_list(value):
    if value == "original":
        return [11, 22, 33, 44, 55]
    if value == "extra":
        return list(range(101, 131))
    try:
        seeds = [int(x) for x in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("请输入 original、extra 或逗号分隔的整数种子") from exc
    if len(set(seeds)) != len(seeds) or not all(0 <= s <= 2**32 - 3001 for s in seeds):
        raise argparse.ArgumentTypeError("种子须在有效范围内，且互不重复")
    return seeds


def main():
    cli = argparse.ArgumentParser(description="联邦学习 · 分块范围验证与加权聚合")
    tasks = cli.add_subparsers(dest="task", required=True)
    study_cli.register(tasks, seed_list, RUNS)
    crypto = tasks.add_parser("crypto", help="签名、分块证明、双行验钥与实际解密")
    crypto.add_argument("--out", default=str(RUNS / "legacy"))
    crypto.add_argument("--case", choices=["clean", "fault"], default="fault")
    crypto.set_defaults(dataset="WDBC", split="iid", seed=11, rounds=2, full_pool=False)
    check = tasks.add_parser("check", help="验证范围边界、分块与编码")
    args = cli.parse_args()
    study_cli.validate(args, cli)
    if args.task == "check":
        from fedfe.crypto.block_proof import regression

        regression()
        return
    folder = new_folder(args)
    datasets = ["WDBC", "Digits"] if args.dataset == "both" else [args.dataset]
    if args.task == "crypto":
        from fedfe.crypto.protocol import run_crypto

        status = run_crypto(folder, fault=args.case == "fault")
        if status != "completed":
            raise RuntimeError(status)
    elif args.task == "blocks":
        from fedfe.crypto.benchmark import run_blocks

        run_blocks(folder, datasets, args.widths, args.repeat)
    else:
        from fedfe.core.study import run_extended

        run_extended(folder, args, datasets)
    (folder / "FINISHED.txt").write_text(
        "Finished. Consult per-run status in the CSV files.\n", encoding="utf8"
    )
    print("Output:", folder)


if __name__ == "__main__":
    main()
