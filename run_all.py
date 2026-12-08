"""Reproduce everything: data, tests, experiments, figures.

    python run_all.py

Accuracy experiments use all cores (about 1-1.5 h on an Apple M2); runtime
experiments are run afterwards, alone, so that timings are not disturbed.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    [sys.executable, "scripts/get_data.py"],
    [sys.executable, "-m", "unittest", "discover", "tests"],
    [sys.executable, "experiments/accuracy.py"],
    [sys.executable, "experiments/runtime.py"],
    [sys.executable, "experiments/figures.py"],
    [sys.executable, "experiments/tables.py"],
]

if __name__ == "__main__":
    for cmd in STEPS:
        print(">>", " ".join(cmd[1:]), flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)
