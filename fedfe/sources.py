"""Check the bundled backend or an explicitly selected upstream checkout."""
import argparse
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path
from urllib.request import urlopen

from fedfe.paths import ROOT, CONFIGS

MANIFEST = json.loads((CONFIGS / "backend.json").read_text(encoding="utf-8"))
REV = MANIFEST["upstream"]
MODULES = MANIFEST["modules"]
TRAINING = ("model", "study", "fedavg", "output_data")
CRYPTO = ("model", "output_data", "block_proof", "protocol")
SOURCE = Path(os.environ.get("FEDFE_ROOT") or ROOT).resolve()


def prepare(names, *, download=False):
    """Never fetch or overwrite packaged sources. Allow explicit legacy checkout setup."""
    for name in names:
        spec = MODULES[name]
        if SOURCE == ROOT:
            path = ROOT.joinpath(*spec["module"].split(".")).with_suffix(".py")
            expected = spec["bundled_sha256"]
        else:
            path = SOURCE / (name + ".py")
            expected = spec["upstream_sha256"]
        if path.is_file():
            data = path.read_bytes()
        elif download and SOURCE != ROOT:
            url = f"https://raw.githubusercontent.com/rx-clear/fedfe/{REV}/{path.name}"
            with urlopen(url, timeout=90) as response:
                data = response.read(1_000_000)
        else:
            raise FileNotFoundError(f"Missing backend file {path}")
        if hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise ValueError(f"Backend version mismatch: {path}. Check configs/backend.json.")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as out:
                out.write(data)


def _load(names, selected):
    prepare(names)
    if SOURCE == ROOT:
        return tuple(importlib.import_module(MODULES[n]["module"]) for n in selected)
    # Only the original flat checkout uses bare imports. Restore the search path.
    for name in names:
        cached = sys.modules.get(name)
        if cached is not None and Path(cached.__file__).resolve() != SOURCE / (name + ".py"):
            raise ImportError(f"Another module already provides {name}")
    sys.path.insert(0, str(SOURCE))
    try:
        return tuple(importlib.import_module(n) for n in selected)
    finally:
        sys.path.remove(str(SOURCE))


def training_modules():
    return _load(TRAINING, ("model", "study"))


def crypto_modules():
    return _load(CRYPTO, ("protocol", "block_proof"))


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    prepare(MODULES, download=True)
    print(f"Verified {len(MODULES)} backend modules in {SOURCE}")


if __name__ == "__main__":
    main()
