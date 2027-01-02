"""CLI for the new, isolated accuracy experiments."""

import argparse
import hashlib
import itertools
import json
import os
import platform
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from .components import COMPONENTS
from .data import ALL, CORE, Data, digest, load
from .gaussian import COMBINED, GAUSSIAN
from .learner import EXTRA, HEAD, METHODS, Engine
from .protocol import CASES, FAULT, QUANT

DEFAULT = ["FedAvg", "FedProx", "FedRep", "FloatHead", "unchecked", "initial", "review", "FedAWA"]


def atomic(p, writer):
    tmp = p.with_suffix(p.suffix + ".tmp")
    with tmp.open("wb") as f:
        writer(f)
    tmp.replace(p)


def save(p, obj):
    atomic(
        p,
        lambda f: f.write(
            json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=1).encode("utf8")
        ),
    )


def skip(data, method, case, opt):
    if method in COMPONENTS and (case not in ("clean", "gauss_bound") or data.outputs not in (1, 10)):
        return "component needs admissible roster and 16 or 160 dimensions"
    if method in (*COMPONENTS, "pf-g1"):
        import shutil
        from importlib.util import find_spec

        from fedfe.paths import ROOT

        imports = {
            "SecAgg-honest": ("Crypto",),
            "RiseFL-L2": ("risefl_interface",),
            "BatchCrypt-packed": ("phe",),
            "pf-g1": ("pyblst",),
            "FedFE-pairing": ("pyblst",),
        }
        deps = imports.get(method, ())
        if method in ("PF-FedFE", "Lepcat-packed", "DCR-MCFE-reference"):
            if not shutil.which("openssl"):
                return "openssl executable missing"
            deps = ("phe", "gmpy2")
        for module in deps:
            if find_spec(module) is None:
                return "missing optional module " + module
        if (
            method == "GoFE-DMCFE"
            and not (ROOT / "runs" / ("gofe.exe" if os.name == "nt" else "gofe")).is_file()
        ):
            return "GoFE binary not built"
    if case != "clean" and opt.rounds < 2:
        return "requires a clean warm-up"
    if case in GAUSSIAN and method in ("FedGH", "Local"):
        return "no matched single model upload"
    if case == "gauss_fit" and method not in QUANT:
        return "requires a scale report"
    if case in (*FAULT, *COMBINED) and method != "pf-g1":
        return "requires PF-G1"
    if case.startswith("overflow") and method not in QUANT:
        return "not an integer submission"
    if case == "within_flip" and method not in HEAD and method in (*EXTRA, "Local"):
        return "no matched shared update"
    if case == "label_shift" and data.task != "single":
        return "not single-label nominal"
    if method in ("FedPAC", "FedGH", "FedClassAvg") and data.task != "single":
        return "class prototypes need single labels"
    if method == "FedBN" and opt.model == "light":
        return "no BN layers"
    if method == "pf-g1" and data.outputs * 16 not in (16, 160):
        return "unsupported PF-G1 dimension"
    if (
        opt.model == "cnn"
        and len(data.shape) != 3
        or opt.model == "cnn3d"
        and len(data.shape) != 4
        or opt.model == "resnet18"
        and len(data.shape) != 3
    ):
        return "model input incompatible"
    return ""


@torch.no_grad()
def predict(engine):
    d = engine.data
    ys = []
    probs = []
    sites = []
    for site, (m, idx) in enumerate(zip(engine.clients, d.test), 1):
        m.eval()
        for s in range(0, len(idx), 256):
            x, y = d.batch(idx[s : s + 256], engine.args.device, False)
            logits = m(x)
            if not torch.isfinite(logits).all():
                raise FloatingPointError("nonfinite prediction")
            p = logits.sigmoid() if d.outputs == 1 or d.task == "multi" else logits.softmax(1)
            if d.outputs == 1:
                p = torch.cat((1 - p, p), dim=1)
            probs.append(p.cpu().numpy())
            ys.append(y.cpu().numpy())
            sites.extend([site] * len(y))
    return {"y": np.concatenate(ys), "p": np.concatenate(probs), "site": np.array(sites, dtype=np.int8)}


def accuracy(pred, mask):
    p = pred["p"][mask]
    y = pred["y"][mask]
    return float(((p >= 0.5 if y.ndim == 2 else p.argmax(1)) == y).mean() * 100)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run_one(data, args, conf, directory):
    directory.mkdir(parents=True, exist_ok=True)
    final = directory / "record.json"
    ck = directory / "resume.pt"
    predfile = directory / "predictions.npz"
    if final.exists():
        r = json.loads(final.read_text(encoding="utf8"))
        if r["config"] != conf:
            raise ValueError("Run directory already used by different configuration")
        if r["status"] == "completed" and sha(predfile) != r["prediction_sha256"]:
            raise ValueError("Corrupt prediction file")
        return "cached"
    method, case, seed = conf["method"], conf["case"], conf["seed"]
    engine = Engine(data, args, method, seed)
    rows = []
    if ck.exists():
        tmp = torch.load(ck, map_location=args.device, weights_only=True)
        if tmp["config"] != conf:
            raise ValueError("Resume mismatch")
        rows = tmp["rows"]
        engine.restore(tmp["model"])
        del tmp
    for step in range(len(rows) + 1, args.rounds + 1):
        start = time.perf_counter()
        info = engine.advance(step, case)
        if args.device == "cuda":
            torch.cuda.synchronize()
        info.update(step=step, step_s=time.perf_counter() - start)
        rows.append(info)
        if not info["committed"]:
            break
        if step == args.rounds or (args.split == "val" and (step == 1 or step % args.eval_every == 0)):
            pred = predict(engine)
            info["peer_acc"] = accuracy(pred, pred["site"] != args.target)
            info["all_acc"] = accuracy(pred, pred["site"] > 0)
        if step != args.rounds and (step % args.checkpoint == 0 or method == "pf-g1"):
            atomic(ck, lambda f: torch.save({"config": conf, "rows": rows, "model": engine.state()}, f))
    r = {
        "config": conf,
        "rows": rows,
        "status": "completed" if rows[-1]["committed"] else rows[-1]["status"],
    }
    if r["status"] == "completed":
        atomic(predfile, lambda f: np.savez_compressed(f, **pred))
        r["prediction_sha256"] = sha(predfile)
        r["model_digest"] = digest(
            *(p.detach().cpu().numpy() for m in engine.clients for p in m.state_dict().values())
        )
    save(final, r)
    ck.unlink(missing_ok=True)
    return r["status"]


def train(args):
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True, warn_only=args.device == "cuda")
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = {
        k: getattr(args, k)
        for k in (
            "rounds",
            "steps",
            "batch",
            "lr",
            "model",
            "device",
            "split",
            "target",
            "eval_every",
            "threads",
        )
    }
    cfg.update(schema=1, torch=str(torch.__version__), numpy=np.__version__)
    config = args.out / "config.json"
    if config.exists() and json.loads(config.read_text()) != cfg:
        raise ValueError("Choose a fresh --out for a different training budget")
    save(config, cfg)
    try:
        rev = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.SubprocessError):
        rev = "unknown"
    tag = str(time.time_ns())
    manifest = args.out / "jobs" / tag
    manifest.mkdir(parents=True)
    save(
        manifest / "system.json",
        {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "git": rev,
            "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
            "argv": __import__("sys").argv,
            "modules": {p.name: sha(p) for p in Path(__file__).parent.glob("*.py")},
        },
    )
    plan = []
    errors = []

    def problem(ds, params, exc):
        errors.append(
            {"dataset": ds, "params": str(params), "reason": repr(exc), "trace": traceback.format_exc()}
        )
        save(manifest / "errors.json", errors)
        print("ERROR", ds, params, repr(exc), flush=True)
        if args.fail_fast:
            raise exc

    print(
        "Candidate runs",
        len(args.datasets) * len(args.seeds) * len(args.methods) * len(args.cases) * len(args.alpha),
        args.device,
        flush=True,
    )
    for ds in args.datasets:
        try:
            pools = load(ds, args.download)
        except Exception as exc:  # noqa: BLE001 - log the failed cell, continue, exit nonzero
            problem(ds, "load", exc)
            continue
        for seed, alpha in itertools.product(args.seeds, args.alpha):
            try:
                data = Data(ds, pools, seed, alpha, args.split)
                splitdir = args.out / "splits" / ds / str(alpha)
                splitdir.mkdir(parents=True, exist_ok=True)
                arrays = {
                    f"{kind}_{i + 1}": ids
                    for kind in ("train", "test")
                    for i, ids in enumerate(getattr(data, kind))
                }
                index = splitdir / f"{seed}.npz"
                if not index.exists():
                    atomic(index, lambda f, arrays=arrays: np.savez_compressed(f, **arrays))
                else:
                    with np.load(index) as f:
                        if not all(np.array_equal(f[k], v) for k, v in arrays.items()):
                            raise ValueError("Split mismatch")
            except Exception as exc:  # noqa: BLE001 - log the failed cell, continue, exit nonzero
                problem(ds, (seed, alpha), exc)
                continue
            for method, case in itertools.product(args.methods, args.cases):
                meta = {"dataset": ds, "alpha": alpha, "seed": seed, "method": method, "case": case}
                conf = dict(
                    **cfg,
                    **meta,
                    task=data.task,
                    signature=data.signature,
                    weights=data.weights.tolist(),
                    eval_n=list(map(len, data.test)),
                    split_sha=sha(index),
                    execution="component"
                    if method in COMPONENTS
                    else "encrypted"
                    if method == "pf-g1"
                    else ("simulation" if method in QUANT else "plaintext"),
                )
                location = args.out / "raw" / ds / str(alpha) / str(seed) / method / case
                reason = skip(data, method, case, args)
                try:
                    result = "NA: " + reason if reason else run_one(data, args, conf, location)
                except Exception as exc:  # noqa: BLE001 - log the failed cell, continue, exit nonzero
                    problem(ds, (seed, alpha, method, case), exc)
                    result = "ERROR"
                plan.append(dict(**meta, result=result))
                if reason and method in (*COMPONENTS, "pf-g1") and case == "clean":
                    print("Not run", ds, method, reason, flush=True)
                if not reason:
                    print(len(plan), ds, seed, alpha, method, case, result, flush=True)
            save(manifest / "plan.json", plan)
        del pools
    if errors:
        raise SystemExit(f"{len(errors)} errors, see {manifest}/errors.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "report", "audit", "list"])
    parser.add_argument("--out", type=Path, default=Path("runs/accuracy"))
    parser.add_argument("--datasets", nargs="+", choices=(*ALL, "all"), default=list(CORE[:3]))
    parser.add_argument("--seeds", nargs="+", type=int, default=[101, 102, 103])
    parser.add_argument("--methods", nargs="+", choices=(*METHODS, "all"), default=DEFAULT)
    parser.add_argument("--cases", nargs="+", choices=(*CASES, *GAUSSIAN, "all"), default=["clean"])
    parser.add_argument("--alpha", type=float, nargs="+", default=[0.5], help="0 means IID")
    parser.add_argument("--model", choices=["light", "cnn", "cnn3d", "resnet18"], default="light")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--target", type=int, choices=range(1, 6), default=5)
    for k, n in [
        ("rounds", 50),
        ("steps", 4),
        ("batch", 128),
        ("threads", 1),
        ("eval-every", 5),
        ("checkpoint", 10),
    ]:
        parser.add_argument("--" + k, type=int, default=n)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    a = parser.parse_args()
    if a.action == "list":
        print("Datasets:", *ALL, "\nMethods:", *METHODS, "\nCases:", *CASES, *GAUSSIAN)
        return
    if a.action != "run":
        from .report import build

        build(a.out, a.action == "audit")
        return
    if (
        min(a.rounds, a.steps - 1, a.batch, a.threads, a.eval_every, a.checkpoint, a.lr) <= 0
        or not np.isfinite(a.lr)
        or not all(np.isfinite(x) and x >= 0 for x in a.alpha)
        or min(a.seeds) < 0
    ):
        parser.error("invalid budget, alpha or seed (need steps>=2)")
    for k, full in [("datasets", ALL), ("methods", METHODS), ("cases", CASES)]:
        if "all" in getattr(a, k):
            setattr(a, k, list(full))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    train(a)
