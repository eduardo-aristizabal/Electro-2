"""E4: mide C1b, C2b, C2c y C3a–C3d y guarda results/physics.json (esquema verdicts/1).

    OMP_NUM_THREADS=1 python scripts/validate_physics.py
"""
from __future__ import annotations

import platform
import time
from pathlib import Path

import numpy as np

from vsandwich.benchmark import claims_fem as C
from vsandwich.benchmark.metrics import save_verdicts


def main() -> None:
    verdicts, timing = [], {}
    for f in (C.c1b, C.c2b, C.c2c, C.c3a, C.c3b, C.c3c, C.c3d):
        t = time.perf_counter()
        v, _ = f()
        timing[v.id] = time.perf_counter() - t
        verdicts.append(v)
        print(f"[{timing[v.id]:6.1f}s] {v.id:4s} {v.label:9s} | {v.measure}")
    out = Path(__file__).resolve().parents[1] / "results" / "physics.json"
    save_verdicts(out, verdicts, {"seconds": timing, "python": platform.python_version(), "numpy": np.__version__})
    print("->", out)


if __name__ == "__main__":
    main()
