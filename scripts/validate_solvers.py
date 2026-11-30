"""E5: mide C4a–C4e y guarda results/solvers.json (esquema verdicts/1).

    OMP_NUM_THREADS=1 python scripts/validate_solvers.py
"""
from __future__ import annotations

import platform
import time
from pathlib import Path

import numpy as np

from vsandwich.benchmark import claims_solvers as C
from vsandwich.benchmark.metrics import save_verdicts


def main() -> None:
    verdicts, timing = [], {}
    for f in (C.c4a, C.c4b, C.c4c, C.c4d, C.c4e):
        t = time.perf_counter()
        v, _ = f()
        timing[v.id] = time.perf_counter() - t
        verdicts.append(v)
        print(f"[{timing[v.id]:6.1f}s] {v.id:4s} {v.label:9s} | {v.measure}")
    out = Path(__file__).resolve().parents[1] / "results" / "solvers.json"
    save_verdicts(out, verdicts, {"seconds": timing, "python": platform.python_version(), "numpy": np.__version__})
    print("->", out)


if __name__ == "__main__":
    main()
