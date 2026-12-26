"""Stable repository paths. Explicit user output arguments remain relative to cwd."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
RESULTS = ROOT / "results"
RUNS = ROOT / "runs"
