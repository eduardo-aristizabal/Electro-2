"""Referencia certificada del problema base: [L_256, U_256] (Sec. 4), guardada en tests/data/pb_reference.json.

    python scripts/make_reference.py [--n 256] [--eps-max 5]
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

from vsandwich.benchmark.runner import certified_direct
from vsandwich.problems import cases


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--eps-max", type=float, nargs="+", default=[5.0])
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "tests" / "data" / "pb_reference.json")
    a = ap.parse_args()
    out = {"schema": "pb_reference/1", "n": a.n, "cases": {}}
    for e in a.eps_max:
        t0 = time.perf_counter()
        B = certified_direct(cases.pb(e), a.n).bounds
        out["cases"][f"{e:g}"] = {**asdict(B), "seconds": time.perf_counter() - t0}
        print(e, B)
    a.out.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
