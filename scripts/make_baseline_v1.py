"""E0: congela la salida del bundle v1.0 (oráculo de regresión) en tests/data/baseline_v1.json.

Uso:  python scripts/make_baseline_v1.py --v1 <ruta al paquete v1 desempaquetado>

Reproduce, a precisión completa, la Tabla A.3 (L, U certificadas con orden 12 tras resolver con
orden 6) y la Tabla A.4 (iteraciones de CG/PCG-Jacobi hasta brecha <= tau * suelo) de la propuesta,
llamando a las MISMAS funciones de `benchmarks/certified_cg_demo.py` del bundle v1.0.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

SCHEMA_VERSION = "baseline_v1/1"


def _load_demo(v1_root: Path):
    sys.path.insert(0, str(v1_root))
    spec = importlib.util.spec_from_file_location("certified_cg_demo", v1_root / "benchmarks" / "certified_cg_demo.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def table_a3(fem, Problem) -> list[dict[str, float]]:
    rows = []
    for n in (16, 32, 64, 128):
        ms = fem.build_mesh(n, order=6)
        fs = fem.evaluate_fields(ms, Problem())
        phi, psi = fem.solve_primal(ms, fs), fem.solve_dual(ms, fs)
        me = fem.build_mesh(n, order=12)
        fe = fem.evaluate_fields(me, Problem())
        rows.append({"n": n, "L": fem.lower_bound(me, fe, phi), "U": fem.upper_bound(me, fe, psi)})
    return rows


def table_a4(demo, fem, Problem) -> list[dict[str, object]]:
    rows = []
    for eps_max in (5.0, 50.0):
        prob = Problem(eps_max=eps_max)
        m = fem.build_mesh(64, order=6)
        f = fem.evaluate_fields(m, prob)
        I = m.interior
        K = fem.stiffness(m, f.eps)[I][:, I].tocsr()
        b = fem.load_primal(m, f)[I]
        K1 = fem.stiffness(m, 1.0 / f.eps)
        free = np.arange(1, m.n_nodes)
        K1 = K1[free][:, free].tocsr()
        g = fem.load_dual(m, f)[free]
        c0 = fem.c0_dual(m, f)
        four_pi = fem.FOUR_PI
        L_obj = lambda x, r: b @ x - x @ (four_pi * b - r) / (2 * four_pi)  # noqa: E731
        U_obj = lambda x, r: (c0 + 2 * g @ x + x @ (-g - r)) / (2 * four_pi)  # noqa: E731
        for name, M in (("CG", (None, None)), ("PCG-Jacobi", (1 / K.diagonal(), 1 / K1.diagonal()))):
            _, Ls = demo.pcg_certified(K, four_pi * b, L_obj, M[0], iters=1200)
            _, Us = demo.pcg_certified(K1, -g, U_obj, M[1], iters=1200)
            gap = Us - Ls
            floor = float(gap[-1])
            its = {str(t): int(np.argmax(gap <= t * floor)) for t in (10.0, 3.0, 1.2)}
            rows.append({"eps_max": eps_max, "method": name, "L_conv": float(Ls[-1]), "U_conv": float(Us[-1]),
                         "floor_gap": floor, "iters_to_tau_floor": its})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "tests" / "data" / "baseline_v1.json")
    a = ap.parse_args()
    demo = _load_demo(a.v1.resolve())
    from vsandwich import fem_sandwich as fem  # v1, vía sys.path
    from vsandwich.problems import Problem

    t0 = time.perf_counter()
    out = {
        "schema": SCHEMA_VERSION,
        "source": "vsandwich_codigo.md v1.0 (2026-11-10), benchmarks/certified_cg_demo.py",
        "problem": {"charges": [[1.0, 0.30, 0.35, 0.08], [-0.7, 0.65, 0.60, 0.08]],
                    "disk": [0.5, 0.5, 0.22, 0.04], "eps_max": 5.0},
        "quadrature": {"solve_order": 6, "certify_order": 12},
        "table_A3": table_a3(fem, Problem),
        "table_A4": table_a4(demo, fem, Problem),
        "env": {"python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform()},
    }
    out["seconds"] = time.perf_counter() - t0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("table_A3", "table_A4")}, indent=1))


if __name__ == "__main__":
    main()
