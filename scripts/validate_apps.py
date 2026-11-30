"""Aplicaciones C12–C14 (docs/PLAN_APLICACIONES.md): mide y guarda results/apps.json (esquema verdicts/1).

    OMP_NUM_THREADS=1 python scripts/validate_apps.py
"""
from __future__ import annotations

import platform
import sys
import time
from pathlib import Path

import numpy as np

from vsandwich.benchmark import claims_apps as A
from vsandwich.benchmark.metrics import save_verdicts


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # consola de Windows (cp1252) no codifica λ
    verdicts, timing = [], {}
    for f in (A.c12, A.c13, A.c14):
        t = time.perf_counter()
        v, _ = f()
        timing[v.id] = time.perf_counter() - t
        verdicts.append(v)
        print(f"[{timing[v.id]:6.1f}s] {v.id:4s} {v.label:9s} | {v.measure}", flush=True)
    out = Path(__file__).resolve().parents[1] / "results" / "apps.json"
    save_verdicts(out, verdicts, {"seconds": timing, "python": platform.python_version(), "numpy": np.__version__})
    print("->", out)


if __name__ == "__main__":
    main()
