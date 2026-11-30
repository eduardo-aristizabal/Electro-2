r"""Medidas de C4a–C4e (Sec. 4): escalados, recocido, contraste y tiempo hasta el certificado.

Definiciones fijadas ANTES de medir:
- C4a/C4b: $\varepsilon=1$ con las cargas de PB. (Primer intento con S1a: DEGENERADO, la carga
  $\sin\pi x\sin\pi y$ es autovector exacto de $K$ y CG converge en 1 iteración; desviación D-E5-3.)
- iteraciones = las del solver hasta $\|r\|\le10^{-8}\|b\|$ (C4a, C4b, C4d);
- C4c: error relativo de energía $(J^*-J(x))/|J^*|$ del primal, CG con el mismo número de matvecs;
- C4e: brecha por iteración desde el residuo (cuadratura de resolución); suelo = brecha de la
  solución directa; $k(\tau)$ = primera iteración común con $U_k-L_k\le\tau\cdot$suelo;
  $T(\tau)=t_p(k)+t_d(k)$ + montaje (factorización/coloreado), mediana de 3 repeticiones; $k(\mathrm{rtol}{=}10^{-8})$ = máx(primal, dual);
  el umbral $k(3)\le0.75\,k(\mathrm{rtol})$ se aplica a CG. Gauss–Seidel con presupuesto de 3000 barridos.
"""
from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np
from numpy.typing import NDArray

from ..problems import cases
from ..solvers.annealing import Annealing
from ..solvers.base import Budget, LinearSystem, Trace
from ..solvers.cg import CG
from ..solvers.direct import Direct
from ..solvers.precond import ilu, jacobi
from ..solvers.stationary import GaussSeidel
from .fits import bootstrap_slope, loglog_slope
from .metrics import Verdict
from .runner import build_systems

RTOL = 1e-8


def _iters(solver, s: LinearSystem, rtol: float = RTOL, max_iters: int = 200_000) -> int:
    tr = solver.solve(s, np.zeros(s.n), Budget(max_iters=max_iters, rtol=rtol, record_every=10**9))
    assert tr.converged, "no convergió dentro del presupuesto"
    return int(tr.iters[-1])


def c4a(ns: tuple[int, ...] = (16, 32, 64, 128, 256)) -> tuple[Verdict, dict[str, Any]]:
    its = [_iters(CG(), build_systems(cases.pb(1.0), n)[1]) for n in ns]
    f = loglog_slope(ns, its)
    return (Verdict("C4a", "Iteraciones de CG ~ n (eps = 1)", f"iteraciones {its}; pendiente {f}", "pendiente en [0.9, 1.1]",
                    f.within(0.9, 1.1), {"n": list(ns), "iters": its}), {"n": ns, "iters": its, "fit": f})


def c4b(ns: tuple[int, ...] = (16, 32, 64)) -> tuple[Verdict, dict[str, Any]]:
    its = [_iters(GaussSeidel(), build_systems(cases.pb(1.0), n)[1]) for n in ns]
    f = loglog_slope(ns, its)
    return (Verdict("C4b", "Barridos de Gauss–Seidel ~ n^2", f"barridos {its}; pendiente {f}", "pendiente en [1.8, 2.2]",
                    f.within(1.8, 2.2), {"n": list(ns), "sweeps": its}), {"n": ns, "sweeps": its, "fit": f})


def c4c(n: int = 32, budgets: tuple[int, ...] = (50, 200, 1000, 5000), seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
        ) -> tuple[Verdict, dict[str, Any]]:
    s = build_systems(cases.pb(), n)[1]
    xs = Direct().solve(s).final
    Js = s.value(xs)
    err = lambda x: (Js - s.value(x)) / abs(Js)  # noqa: E731  (>= 0: L es máximo)
    sa = np.array([[err(Annealing(seed=sd, phi_scale=float(np.abs(xs).max())).solve(s, np.zeros(s.n), Budget(max_iters=B)).final)
                    for sd in seeds] for B in budgets])
    cg = np.array([err(CG().solve(s, np.zeros(s.n), Budget(max_iters=B - 1, rtol=0.0, record_every=10**9)).final)
                   for B in budgets])  # B matvecs = 1 inicial + (B-1) iteraciones
    med = np.median(sa, axis=1)
    ratio = med[-1] / max(cg[-1], np.finfo(float).tiny)
    ok = med[-1] >= 1e3 * max(cg[-1], 0.0)
    return (Verdict("C4c", "El recocido no es competitivo frente a CG",
                    f"a 5000 barridos: SA mediana {med[-1]:.2e} vs CG {cg[-1]:.2e} (razón {ratio:.1e})",
                    "SA >= 1e3 x CG (mediana) a 5000 barridos", bool(ok), {"budgets": list(budgets), "sa": sa, "cg": cg}),
            {"budgets": budgets, "sa": sa, "cg": cg})


def c4d(cs: tuple[float, ...] = (2, 8, 32, 128, 512), n: int = 64) -> tuple[Verdict, dict[str, Any]]:
    res: dict[str, list[int]] = {}
    for c in cs:
        _, sp_, sd = build_systems(cases.pb(c), n)
        for name, s in (("primal", sp_), ("dual", sd)):
            res.setdefault(f"CG-{name}", []).append(_iters(CG(), s))
            res.setdefault(f"PCG-J-{name}", []).append(_iters(CG(jacobi(s.K)), s))
    fits = {k: loglog_slope(cs, v) for k, v in res.items()}
    ok_cg = all(fits[f"CG-{k}"].within(0.35, 0.65) for k in ("primal", "dual"))
    ok_j = all(fits[f"PCG-J-{k}"].slope <= 0.30 for k in ("primal", "dual"))
    return (Verdict("C4d", "Escalado de iteraciones con el contraste c",
                    "; ".join(f"{k}: {v}" for k, v in fits.items()),
                    "CG: exponente en [0.35, 0.65]; PCG-Jacobi: exponente <= 0.30", ok_cg and ok_j,
                    {"c": list(cs), "iters": res, "ok_cg": ok_cg, "ok_jacobi": ok_j}), {"c": cs, "iters": res, "fits": fits})


Factory = Callable[[LinearSystem], Any]
METHODS: dict[str, tuple[Factory, int]] = {
    "CG": (lambda s: CG(), 20_000), "PCG-Jacobi": (lambda s: CG(jacobi(s.K)), 20_000),
    "PCG-ILU": (lambda s: CG(ilu(s.K)), 20_000), "Gauss–Seidel": (lambda s: GaussSeidel(), 3_000),
}


def _run(make: Factory, s: LinearSystem, max_iters: int) -> tuple[Trace, float]:
    """Traza y tiempo de montaje del solver (factorización ILU, coloreado, ...)."""
    t0 = time.perf_counter()
    solver = make(s)
    setup = time.perf_counter() - t0
    return solver.solve(s, np.zeros(s.n), Budget(max_iters=max_iters, rtol=1e-12, record_every=1)), setup


def _first(mask: NDArray) -> int:
    return int(np.argmax(mask)) if mask.any() else -1


def time_to_certificate(c: float, n: int = 64, taus: tuple[float, ...] = (10.0, 3.0, 1.2), reps: int = 3
                        ) -> dict[str, Any]:
    _, sp_, sd = build_systems(cases.pb(c), n)
    floor = Direct().solve(sd).objective[0] - Direct().solve(sp_).objective[0]
    out: dict[str, Any] = {"floor": float(floor), "methods": {}}
    for name, (make, cap) in METHODS.items():
        runs = [(_run(make, sp_, cap), _run(make, sd, cap)) for _ in range(reps)]
        (tp, _), (td, _) = runs[0]
        m = min(len(tp.iters), len(td.iters))
        gap = td.objective[:m] - tp.objective[:m]
        ks = {t: _first(gap <= t * floor) for t in taus}
        T = {t: (float(np.median([a.seconds[ks[t]] + sa + b.seconds[ks[t]] + sb for (a, sa), (b, sb) in runs]))
                 if ks[t] >= 0 else float("nan")) for t in taus}
        k_rtol = max(_first(tp.residuals <= RTOL), _first(td.residuals <= RTOL))
        out["methods"][name] = {"k": ks, "T": T, "k_rtol": k_rtol, "L": tp.objective, "U": td.objective,
                                "mono_L": bool(np.all(np.diff(tp.objective) >= -1e-12)),
                                "mono_U": bool(np.all(np.diff(td.objective) <= 1e-12))}
    return out


def c4e(cs: tuple[float, ...] = (5.0, 50.0), n: int = 64) -> tuple[Verdict, dict[str, Any]]:
    data = {c: time_to_certificate(c, n) for c in cs}
    ok, txt = True, []
    for c, d in data.items():
        cg = d["methods"]["CG"]
        ok &= cg["mono_L"] and cg["mono_U"] and 0 <= cg["k"][3.0] <= 0.75 * cg["k_rtol"]
        txt.append(f"c={c:g}: CG k(3)={cg['k'][3.0]} vs k(rtol)={cg['k_rtol']}, monótonas={cg['mono_L'] and cg['mono_U']}")
    table = {c: {m: {"k": v["k"], "T": v["T"]} for m, v in d["methods"].items()} for c, d in data.items()}
    return (Verdict("C4e", "Cotas por iteración y tiempo hasta el certificado", "; ".join(txt),
                    "CG: L_k no decreciente y U_k no creciente (1e-12); k(tau=3) <= 0.75 k(rtol=1e-8)", bool(ok),
                    {"table": table}), data)


__all__ = ["c4a", "c4b", "c4c", "c4d", "c4e", "time_to_certificate", "bootstrap_slope"]
