"""Benchmark authenticated share distribution on the public first-round inputs."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys

from experiments.cohort_inputs import TASKS, SIZES
from experiments.cohort import hashes
from experiments.dim_inputs import sha_file
from experiments.dimension import cpu_model
from fedfe.paths import ROOT
from fedfe.sources import prepare, CRYPTO

MODES = ("original", "tree", "holders", "both")


def files():
    return {**hashes(), "fedfe/crypto/distribution.py": sha_file(ROOT / "fedfe/crypto/distribution.py")}


def grid(cfg):
    tasks = []
    for trial in range(1, cfg["repeat"] + 1):
        for n in sorted(cfg["sizes"], reverse=True):
            for k, ds in enumerate(cfg["datasets"]):
                full = cfg["controls"] == "all" or (cfg["controls"] == "first" and k == 0)
                modes = MODES if full else ("original", "both")
                if (k + trial + n // 10) % 2 == 0:
                    modes = tuple(reversed(modes))
                tasks.extend((ds, n, trial, m) for m in modes)
    return tasks


def name(job):
    ds, n, trial, mode = job
    return f"{ds}_{n:02}_{trial:03}_{mode}.json"


def execute(job):
    ds, n, trial, mode = job
    cmd = [sys.executable, "-m", "experiments.cohort_worker", ds, str(n), str(trial)]
    if mode != "original":
        cmd.append(mode)
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    if proc.returncode:
        raise RuntimeError(f"{job}: " + proc.stderr[-2000:])
    return dict(mode=mode, **json.loads(proc.stdout))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+", choices=TASKS, default=list(TASKS))
    ap.add_argument("--sizes", nargs="+", type=int, choices=SIZES, default=list(SIZES))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument(
        "--controls",
        choices=("first", "all", "none"),
        default="first",
        help="Run the two individual optimizations on the first task, all tasks or none",
    )
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if (
        not 1 <= a.workers <= 16
        or not 1 <= a.repeat <= 100
        or any(len(set(x)) != len(x) for x in (a.datasets, a.sizes))
    ):
        ap.error("Use distinct sets and sizes, 1-16 workers and 1-100 repetitions")
    prepare(CRYPTO)
    cfg = dict(
        version=1,
        datasets=a.datasets,
        sizes=a.sizes,
        repeat=a.repeat,
        workers=a.workers,
        controls=a.controls,
        system=platform.system(),
        machine=platform.machine(),
        cpu=cpu_model(),
        python=platform.python_version(),
        py_ecc=version("py-ecc"),
        hashes=files(),
    )
    samples = a.out / "samples"
    meta = a.out / "config.json"
    jobs = grid(cfg)
    if a.resume:
        if json.loads(meta.read_text(encoding="utf8")) != cfg:
            raise ValueError("Run configuration or implementation has changed")
        from fedfe.analysis.delivery import check_saved

        check_saved(a.out, cfg, partial=True)
    else:
        a.out.mkdir(parents=True, exist_ok=False)
        samples.mkdir()
        meta.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf8")
    todo = [job for job in jobs if not (samples / name(job)).exists()]
    if todo:
        (a.out / "FINISHED.txt").unlink(missing_ok=True)
    print(len(jobs), "sessions,", len(todo), "pending, workers", a.workers, flush=True)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        pending = {pool.submit(execute, j): j for j in todo}
        try:
            for done, f in enumerate(as_completed(pending), len(jobs) - len(todo) + 1):
                job = pending[f]
                row = f.result()
                target = samples / name(job)
                tmp = target.with_suffix(".tmp")
                tmp.write_text(json.dumps(row, indent=2) + "\n", encoding="utf8")
                tmp.replace(target)
                online = sum(x["online_ns"] for x in row["attempts"]) / 1e9
                print(f"[{done}/{len(jobs)}]", *job, round(online, 2), "s", flush=True)
        except BaseException:
            for f in pending:
                f.cancel()
            raise
    (a.out / "FINISHED.txt").write_text("complete\n", encoding="utf8")


if __name__ == "__main__":
    main()
