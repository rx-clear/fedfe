"""每次实验在单独的目录写入 UTF-8 CSV 和配置信息。"""

import csv
import json
import platform
import sys
from datetime import datetime
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path


def save(folder, name, rows):
    if not rows:
        return
    destination = folder / name
    temporary = destination.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(destination)


def new_folder(args):
    folder = Path(args.out).resolve() / (
        datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_" + args.task
    )
    folder.mkdir(parents=True)
    packages = {}
    for library in ("numpy", "scipy", "scikit-learn", "matplotlib", "cryptography", "py-ecc"):
        try:
            packages[library] = version(library)
        except PackageNotFoundError:
            packages[library] = None
    metadata = {
        "args": vars(args),
        "python": sys.version,
        "platform": platform.platform(),
        "versions": packages,
        "clients": 5,
        "t": 3,
        "f": 2,
        "min_contributors": 4,
        "scale": 512,
        "limit": 31,
        "profile": "range_only_v1",
        "direction_verification": False,
        "dirichlet_alpha": (
            getattr(args, "alphas", getattr(args, "alpha", 0.5))
            if getattr(args, "split", "") != "iid"
            else None
        ),
    }
    if args.task in ("fedavg", "blocks"):
        for key in (
            "t",
            "f",
            "min_contributors",
            "scale",
            "limit",
        ):
            metadata.pop(key)
    if args.task == "blocks":
        metadata.update(
            clients_measured=1,
            fixture="WDBC or Digits, iid, seed 11, round 2",
            dirichlet_alpha=None,
        )
    if args.task in ("fedavg", "compare", "robust", "sweep"):
        from fedfe.core.study import METHODS, VARIANTS

        methods = METHODS[args.task]
        for key in ("t", "f"):
            metadata.pop(key, None)
        metadata.update(
            plaintext_simulation=True,
            methods=methods,
            sgd_only=[m for m in methods if m in ("fedavg", "fedprox", "local")],
            quantized_methods=[m for m in methods if VARIANTS[m].quantized],
            range_checked_methods=[m for m in methods if VARIANTS[m].checked],
        )
    if args.task in ("compare", "robust", "sweep"):
        metadata.update(
            matched_optimizer="3 x 0.15 for H,b then 1 x 0.10 for A,a",
        )
    (folder / "config.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Results:", folder, flush=True)
    return folder
