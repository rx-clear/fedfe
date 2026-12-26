"""只做范围验证的实验入口。默认异常组仅改变一个量化坐标。"""

import argparse
import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
from fedfe.core.output_data import new_folder
from experiments import study_cli

from fedfe.paths import RUNS
from fedfe.range_check.policy import LIMIT, MODES, SCALES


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
    crypto.add_argument("--seed", type=int, default=11)
    crypto.add_argument("--rounds", type=study_cli.positive_int, default=2)
    crypto.add_argument("--verify-workers", type=int, choices=range(1, 6), default=1,
                        help="服务端范围证明验证进程数，1 为串行")
    crypto.add_argument("--compare-verification", action="store_true",
                        help="对同一批提交额外做串行复核，记录两种验证耗时")
    crypto.set_defaults(dataset="WDBC", split="iid", full_pool=False)
    for task in ("compare", "robust", "sweep", "crypto", "blocks"):
        parser = tasks.choices[task]
        parser.add_argument("--quantization", choices=MODES, default="dynamic",
                            help="默认动态无裁剪，fixed 固定无裁剪，legacy 复现旧版裁剪")
        parser.add_argument("--scale", type=int, choices=SCALES, help="仅 fixed 可设，默认 512")
        if task in ("compare", "robust", "sweep"):
            parser.add_argument("--limit", type=int, help="仅 fixed 明文实验可设，默认 31")
    tasks.add_parser("check", help="验证范围边界、分块与编码")
    args = cli.parse_args()
    study_cli.validate(args, cli)
    if args.task == "crypto":
        if not 0 <= args.seed <= 2**32 - 3001:
            cli.error("种子超出有效范围")
        if args.compare_verification and args.verify_workers == 1:
            cli.error("--compare-verification 需要 --verify-workers 2 至 5")
    if hasattr(args, "quantization"):
        limit = getattr(args, "limit", None)
        if args.quantization != "fixed" and (args.scale is not None or limit is not None):
            cli.error("设置 --scale 或 --limit 时需要指定 --quantization fixed")
        if limit is not None and not 1 <= limit <= LIMIT:
            cli.error(f"--limit 应在 1 至 {LIMIT} 之间")
    if args.task == "check":
        from fedfe.crypto.block_proof import regression

        regression()
        return
    folder = new_folder(args)
    datasets = ["WDBC", "Digits"] if args.dataset == "both" else [args.dataset]
    if args.task == "crypto":
        from fedfe.crypto.protocol import run_crypto

        status = run_crypto(folder, seed=args.seed, rounds=args.rounds, fault=args.case == "fault",
                            quantization=args.quantization, scale=args.scale,
                            verify_workers=args.verify_workers,
                            compare_verification=args.compare_verification)
        if status != "completed":
            raise SystemExit(f"{status}，请查看 {folder} 内的量化和状态记录")
    elif args.task == "blocks":
        from fedfe.crypto.benchmark import run_blocks

        run_blocks(folder, datasets, args.widths, args.repeat,
                   quantization=args.quantization, scale=args.scale)
    else:
        from fedfe.core.study import run_extended

        run_extended(folder, args, datasets)
    (folder / "FINISHED.txt").write_text(
        "Finished. Consult per-run status in the CSV files.\n", encoding="utf8"
    )
    print("Output:", folder)


if __name__ == "__main__":
    main()
