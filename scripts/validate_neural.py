"""E6: mide C5a, C5b, C6 y guarda results/neural.json.

    OMP_NUM_THREADS=1 python scripts/validate_neural.py
"""
from __future__ import annotations

import platform
import time
from pathlib import Path

import jax

from vsandwich.benchmark.claims_neural import run_all
from vsandwich.benchmark.metrics import save_verdicts


def main() -> None:
    t = time.perf_counter()
    verdicts, d = run_all()
    for v in verdicts:
        print(f"{v.id:4s} {v.label:9s} | {v.measure}")
    meta = {"seconds_total": time.perf_counter() - t, "train_seconds": {"phi": d["r_phi"].seconds, "psi": d["r_psi"].seconds},
            "python": platform.python_version(), "jax": jax.__version__}
    save_verdicts(Path(__file__).resolve().parents[1] / "results" / "neural.json", verdicts, meta)
    print(meta)


if __name__ == "__main__":
    main()
