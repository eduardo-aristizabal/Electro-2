r"""Medidas y veredictos de C1b, C2b, C2c y C3a–C3d (umbrales literales de la Sec. 4 del plan).

Cada función devuelve `(Verdict, datos)`; los datos alimentan figuras y tablas del notebook.
"""
from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from ..fem.assemble2d import eval_q1
from ..fem.certify import bounds, cert_quadrature, gap_indicator, lower_value
from ..fem.forces import hf_force_x
from ..fem.mesh2d import Mesh2D
from ..problems import cases
from ..problems.problem import Problem
from ..quadrature.cutcell import Circle
from ..quadrature.gauss import QuadBlock, build_quadrature, gauss_legendre_01
from .fits import loglog_slope
from .metrics import Verdict
from .runner import Solved, certified_direct

EIGHT_PI = 8 * np.pi


def _row(s: Solved, n: int) -> dict[str, float]:
    B = s.bounds
    return {"n": n, "L": B.L, "U": B.U, "gap": B.gap, "dq_L": B.dq_L, "dq_U": B.dq_U, "dg_L": B.dg_L,
            "t_solve": s.solve_seconds, "t_cert": s.certify_seconds}


# ------------------------------------------------------------------------------------------- C1b
def c1b(ns: tuple[int, ...] = (16, 32, 64, 128, 256)) -> tuple[Verdict, dict[str, Any]]:
    rows = [_row(certified_direct(cases.pb(), n), n) for n in ns]
    h = 1 / np.array(ns, float)
    fit = loglog_slope(h, [r["gap"] for r in rows])
    nested = all(b["L"] - b["dq_L"] >= a["L"] - a["dq_L"] and b["U"] + b["dq_U"] <= a["U"] + a["dq_U"]
                 for a, b in zip(rows[:-1], rows[1:]))
    ok = fit.within(1.8, 2.2) and nested
    return Verdict("C1b", "Brecha O(h^2) con eps suave; intervalos anidados", f"pendiente {fit}; anidados={nested}",
                   "pendiente en [1.8, 2.2] e intervalos anidados", ok, {"rows": rows}), {"rows": rows, "fit": fit}


# ------------------------------------------------------------------------------------------- C2b
def c2b(n: int = 32) -> tuple[Verdict, dict[str, Any]]:
    out, ok = [], True
    for make in (cases.s1a, cases.s1b):
        B = certified_direct(make(), n).bounds
        lo, up = cases.W_S1 - B.L, B.U - cases.W_S1
        err = abs(lo + up - B.gap)
        ok &= err <= 1e-12 and lo >= -B.dq_L and up >= -B.dq_U
        out.append({"case": make().name, "W-L": lo, "U-W": up, "U-L": B.gap, "sum_err": err})
    return Verdict("C2b", "(W-L)+(U-W)=U-L, ambas >= 0", "; ".join(f"{r['case']}: W-L={r['W-L']:.3e}, U-W={r['U-W']:.3e}, err={r['sum_err']:.1e}" for r in out),
                   "suma exacta a 1e-12; ambas >= -dq", ok, {"rows": out}), {"rows": out}


# ------------------------------------------------------------------------------------------- C2c
def exact_error_per_element(problem: Problem, mesh: Mesh2D, phi: NDArray, grad_exact) -> NDArray:
    q = build_quadrature(mesh.n, 12)
    out = np.zeros(mesh.n_elems)
    for b in q.blocks:
        X, Y = q.points(b)
        _, gx, gy = eval_q1(mesh, q, b, phi)
        ex, ey = grad_exact(X, Y)
        r = q.weights(b) * problem.dielectric(X, Y) * ((ex - gx) ** 2 + (ey - gy) ** 2) / EIGHT_PI
        out += np.bincount(b.elem, weights=r.sum(axis=1), minlength=mesh.n_elems)
    return out


def grad_s1(x: NDArray, y: NDArray) -> tuple[NDArray, NDArray]:
    return np.pi * np.cos(np.pi * x) * np.sin(np.pi * y), np.pi * np.sin(np.pi * x) * np.cos(np.pi * y)


def c2c(n: int = 32) -> tuple[Verdict, dict[str, Any]]:
    p = cases.s1b()
    s = certified_direct(p, n)
    ind = gap_indicator(p, s.mesh, build_quadrature(n, 12), s.phi, s.psi)
    err = exact_error_per_element(p, s.mesh, s.phi, grad_s1)
    rho = float(stats.spearmanr(ind, err).statistic)
    eff = s.bounds.gap / (cases.W_S1 - s.bounds.L)
    ok = rho >= 0.8 and 1 <= eff <= 4
    return (Verdict("C2c", "El integrando de la brecha es un indicador local de error",
                    f"Spearman={rho:.3f}; eficacia (U-L)/(W-L)={eff:.3f}", "Spearman >= 0.8; eficacia en [1, 4]", ok,
                    {"spearman": rho, "efficiency": eff, "n": n}),
            {"indicator": ind.reshape(n, n), "error": err.reshape(n, n), "spearman": rho, "efficiency": eff})


# ------------------------------------------------------------------------------------------- C3a
def c3a(ns: tuple[int, ...] = (8, 16, 32, 64, 128)) -> tuple[Verdict, dict[str, Any]]:
    data, ok, txt = {}, True, []
    h = 1 / np.array(ns, float)
    for make in (cases.s1a, cases.s1b):
        rows = []
        for n in ns:
            s = certified_direct(make(), n)
            x, y = s.mesh.xy
            rows.append({"n": n, "err_inf": float(np.abs(s.phi - cases.exact_s1(x, y)).max()), "W-L": cases.W_S1 - s.bounds.L,
                         "U-W": s.bounds.U - cases.W_S1})
        f1, f2 = loglog_slope(h, [r["err_inf"] for r in rows]), loglog_slope(h, [r["W-L"] for r in rows])
        ok &= f1.within(1.8, 2.2) and f2.within(1.8, 2.2)
        txt.append(f"{make().name}: |e|_inf {f1}, W-L {f2}")
        data[make().name] = {"rows": rows, "fit_err": f1, "fit_WL": f2}
    return Verdict("C3a", "Orden 2 (manufacturadas S1a, S1b)", "; ".join(txt), "pendientes en [1.8, 2.2]", ok,
                   {k: v["rows"] for k, v in data.items()}), data


# ------------------------------------------------------------------------------------------- C3b
def _dy_eval(mesh: Mesh2D, phi: NDArray, rows_j: int, t: float, s_pts: NDArray) -> NDArray:
    r"""$\partial_y\varphi_h$ en la fila de elementos `rows_j`, coordenada de referencia t, puntos s."""
    q = build_quadrature(mesh.n, 2)
    elem = np.arange(mesh.n) * mesh.n + rows_j
    blk = QuadBlock(elem, np.broadcast_to(s_pts, (1, s_pts.size)), np.full((1, s_pts.size), t), np.ones((1, s_pts.size)))
    return eval_q1(mesh, q, blk, phi)[2]


def dy_jump(p: Problem, mesh: Mesh2D, phi: NDArray, a: float) -> float:
    r"""Salto relativo puntual de $D_y=-\varepsilon\partial_y\varphi_h$ en $y=a^\pm$: $\max|D_y^+-D_y^-|/\max|D_y|$."""
    s_pts = gauss_legendre_01(4).t
    e1, e2 = p.dielectric.eps1, p.dielectric.eps2  # type: ignore[attr-defined]
    ja = a * mesh.n
    if abs(ja - round(ja)) < 1e-12:  # interfaz en una arista de la malla
        j = int(round(ja))
        dm, dp = _dy_eval(mesh, phi, j - 1, 1.0, s_pts), _dy_eval(mesh, phi, j, 0.0, s_pts)
    else:
        j = int(np.floor(ja))
        dm = dp = _dy_eval(mesh, phi, j, ja - j, s_pts)
    Dm, Dp = -e1 * dm, -e2 * dp
    return float(np.max(np.abs(Dp - Dm)) / max(np.max(np.abs(Dm)), np.max(np.abs(Dp))))


def c3b(ns: tuple[int, ...] = (16, 32, 64, 128), V: float = 1.0) -> tuple[Verdict, dict[str, Any]]:
    # Alineado
    pa = cases.s2(0.5)
    sa = certified_direct(pa, 16)
    E_a = cases.s2_exact(0.5)
    jump_a = dy_jump(pa, sa.mesh, sa.phi, 0.5)
    phi_t = V * sa.mesh.xy[1]
    L_t = lower_value(pa, sa.mesh, cert_quadrature(pa, 16).primary, phi_t)
    S = 0.5 / 1.0 + 0.5 / 4.0
    D = V / S
    formula = sum(e * 0.5 * (D / e - V) ** 2 for e in (1.0, 4.0)) / EIGHT_PI
    trial_err = abs((E_a - L_t) - formula)
    # No alineado
    rows = []
    for n in ns:
        p = cases.s2(0.37)
        s = certified_direct(p, n)
        rows.append({"n": n, **{k: v for k, v in _row(s, n).items() if k in ("L", "U", "gap", "dq_L", "dq_U")},
                     "contains": s.bounds.contains(cases.s2_exact(0.37)), "jump": dy_jump(p, s.mesh, s.phi, 0.37)})
    fj = loglog_slope(1 / np.array(ns, float), [r["jump"] for r in rows])
    ok_a = sa.bounds.gap <= 1e-10 and jump_a <= 1e-10 and trial_err <= 1e-10
    ok_n = all(r["contains"] for r in rows) and fj.slope >= 0.8
    v = Verdict("C3b", "Dos capas: D_n continuo es natural; energía analítica",
                f"alineado: U-L={sa.bounds.gap:.1e}, salto={jump_a:.1e}, |trial-fórmula|={trial_err:.1e}; "
                f"no alineado: contiene E* en {sum(r['contains'] for r in rows)}/{len(rows)}, pendiente del salto {fj}",
                "alineado: U-L<=1e-10, salto<=1e-10, trial a 1e-10; no alineado: contiene E*, pendiente del salto >= 0.8",
                ok_a and ok_n, {"aligned_ok": ok_a, "nonaligned_ok": ok_n, "rows": rows})
    return v, {"aligned": sa, "rows": rows, "fit_jump": fj, "trial": (L_t, formula), "E_a": E_a}


# ------------------------------------------------------------------------------------------- C3c
def _L(p: Problem, n: int) -> tuple[float, Solved]:
    s = certified_direct(p, n)
    return s.bounds.L, s


def slab_force(make, x_s: float, n: int, dx: float = 0.02) -> dict[str, float]:
    Lp, _ = _L(make(x_s + dx), n)
    Lm, _ = _L(make(x_s - dx), n)
    L0, s0 = _L(make(x_s), n)
    F_df = -(Lp - Lm) / (2 * dx)
    F_hf = hf_force_x(s0.mesh, cert_quadrature(s0.problem, n).primary, s0.phi, s0.problem.dielectric.d_dx)
    return {"F_df": F_df, "F_hf": F_hf, "E_star_L": L0, "U": s0.bounds.U}


def c3c(n_a: int = 64, n_b: int = 128) -> tuple[Verdict, dict[str, Any]]:
    a = slab_force(cases.s3a, 0.5, n_a)
    F_an = cases.s3a_force()
    rel_a = max(abs(a["F_df"] - F_an), abs(a["F_hf"] - F_an), abs(a["F_df"] - a["F_hf"])) / F_an
    b = slab_force(cases.s3b, 0.5, n_b)
    rel_b = abs(b["F_df"] - b["F_hf"]) / abs(b["F_hf"])
    ok = rel_a <= 1e-6 and rel_b <= 0.02 and b["F_hf"] > 0 and b["F_df"] > 0
    return (Verdict("C3c", "Losa: F = 1/2 V^2 dC/dx = -(1/8pi) int E^2 grad eps",
                    f"S3a: discrepancia relativa máx {rel_a:.1e} (F={F_an:.6f}); S3b: |DF-HF|/HF={rel_b:.2e}, F_HF={b['F_hf']:.5f}",
                    "S3a: tres vías a 1e-6 relativo; S3b (n=128): <= 2 %, F > 0", ok,
                    {"S3a": a | {"F_analytic": F_an, "rel": rel_a}, "S3b": b | {"rel": rel_b}}),
            {"S3a": a, "S3b": b, "F_analytic": F_an})


def slab_sweep(make, xs: NDArray, n: int) -> list[dict[str, float]]:
    out = []
    for x_s in xs:
        s = certified_direct(make(float(x_s)), n)
        out.append({"x_s": float(x_s), **{k: v for k, v in asdict(s.bounds).items() if k in ("L", "U", "dq_L", "dq_U")}})
    return out


# ------------------------------------------------------------------------------------------- C3d
def cylinder_energy(c: float, order: int = 400) -> float:
    r"""$\mathcal E_*=-\frac1{8\pi}\oint g\,\partial_n\varphi_{\rm out}\,ds$ por cuadratura 1D."""
    from ..problems.boundary import SIDES, outward_normal, side_points
    f = cases.CylinderField(c)
    r = gauss_legendre_01(order)
    tot = 0.0
    for sd in SIDES:
        x, y = side_points(sd, r.t)
        gx, gy = f.grad_out(x, y)
        nx, ny = outward_normal(sd)
        tot += float(np.sum(r.w * f(x, y) * (gx * nx + gy * ny)))
    return -tot / EIGHT_PI


def mean_Ex_core(s: Solved, a: float = 0.2) -> float:
    q = build_quadrature(s.mesh.n, 6, Circle(0.5, 0.5, a / 2), level=6)
    num = den = 0.0
    for b in q.blocks:
        X, Y = q.points(b)
        _, gx, _ = eval_q1(s.mesh, q, b, s.phi)
        ind = ((X - 0.5) ** 2 + (Y - 0.5) ** 2 < (a / 2) ** 2) * q.weights(b)
        num += float(np.sum(ind * -gx))
        den += float(np.sum(ind))
    return num / den


def c3d(cs: tuple[float, ...] = (2, 8, 32, 128), ns: tuple[int, ...] = (16, 32, 64, 128)) -> tuple[Verdict, dict[str, Any]]:
    out, ok_c, ok_e, ok_s, fits = {}, True, True, True, {}
    for c in cs:
        E = cylinder_energy(c)
        rows = []
        for n in ns:
            s = certified_direct(cases.s4(c), n)
            Ex = mean_Ex_core(s)
            Ein = cases.CylinderField(c).E_inside
            rows.append(_row(s, n) | {"E_star": E, "contains": s.bounds.contains(E), "Ex_core": Ex,
                                      "Ex_rel_err": abs(Ex - Ein) / Ein})
        fit = loglog_slope(1 / np.array(ns, float), [r["gap"] for r in rows])
        ok_c &= all(r["contains"] for r in rows)
        ok_e &= rows[-1]["Ex_rel_err"] <= 0.02
        ok_s &= fit.within(0.8, 1.3)
        out[c], fits[c] = rows, fit
    msg = "; ".join(f"c={c:g}: err E_x={out[c][-1]['Ex_rel_err']:.2%}, pendiente {fits[c]}" for c in cs)
    return (Verdict("C3d", "Cilindro: E_in = 2E0/(eps+1); orden 1 de la brecha (interfaz no ajustada)",
                    msg + f"; contiene E* siempre: {ok_c}",
                    "err E_x <= 2 % a n=128 para todo c; bracket contiene E*; pendiente de la brecha en [0.8, 1.3]",
                    ok_c and ok_e and ok_s, {"rows": out, "ok": [ok_c, ok_e, ok_s]}),
            {"rows": out, "fits": fits})


# ------------------------------------------------------------------------------------- C1a, C2a
def c1a(ref: tuple[float, float], ns: tuple[int, ...] = (8, 16, 32), count: int = 200, adv_steps: int = 500,
        seed: int = 0) -> tuple[Verdict, dict[str, Any]]:
    """Propiedad (vectores aleatorios no centrados, amplitudes log-uniformes) + ataque adversario."""
    from ..fem.dual_stream import dual_system
    from ..fem.primal import primal_system
    from .adversary import nesterov
    from .runner import build_systems
    L_ref, U_ref = ref
    p = cases.pb()
    rng = np.random.default_rng(seed)
    Ls, Us, viol = [], [], 0
    for n in ns:
        m, sp_, sd = build_systems(p, n)
        cq = cert_quadrature(p, n)
        for _ in range(count):
            amp = 10 ** rng.uniform(-3, 3, 2)
            B = bounds(p, m, cq, sp_.expand(amp[0] * rng.normal(size=sp_.n)), sd.expand(amp[1] * rng.normal(size=sd.n)))
            Ls.append(B.L)
            Us.append(B.U)
            viol += (B.L - B.dq_L > U_ref) + (B.U + B.dq_U < L_ref)
    adv = []
    for n in ns[:2]:
        m = Mesh2D(n)
        cq = cert_quadrature(p, n)
        sp12, sd12 = primal_system(p, m, cq.primary), dual_system(p, m, cq.primary)
        B = bounds(p, m, cq, sp12.expand(nesterov(sp12, rng.normal(size=sp12.n), adv_steps)),
                   sd12.expand(nesterov(sd12, rng.normal(size=sd12.n), adv_steps)))
        viol += (B.L - B.dq_L > U_ref) + (B.U + B.dq_U < L_ref)
        adv.append({"n": n, "L": B.L, "U": B.U})
    total = len(Ls) + len(adv)
    return (Verdict("C1a", "L_h <= E* <= U_h para CUALQUIER phi_h, psi_h", f"violaciones {viol} de {2 * total} comprobaciones "
                    f"({len(Ls)} pares aleatorios, n={list(ns)}; ataque adversario {adv_steps} pasos)",
                    "0 violaciones de L - dq <= U_256 y U + dq >= L_256", viol == 0, {"violations": viol, "adversary": adv}),
            {"L": np.array(Ls), "U": np.array(Us), "adversary": adv})


def c2a(n: int = 32, k_iter: int = 30) -> tuple[Verdict, dict[str, Any]]:
    """Identidad de la brecha para óptimos, iterados de CG y vectores aleatorios (misma cuadratura)."""
    from ..fem.certify import gap_value
    from ..solvers.base import Budget
    from ..solvers.cg import CG
    rng = np.random.default_rng(1)
    worst, rows = 0.0, []
    for p in (cases.pb(), cases.s1b(), cases.s2(0.37), cases.s3a(), cases.s4(8.0)):
        s = certified_direct(p, n)
        cq = cert_quadrature(p, n)
        tp = CG().solve(s.sys_p, np.zeros(s.sys_p.n), Budget(max_iters=k_iter, rtol=0.0, record_every=10))
        td = CG().solve(s.sys_d, np.zeros(s.sys_d.n), Budget(max_iters=k_iter, rtol=0.0, record_every=10))
        trials = [(s.phi, s.psi), (s.sys_p.expand(tp.final), s.sys_d.expand(td.final)),
                  (s.sys_p.expand(rng.normal(size=s.sys_p.n)), s.sys_d.expand(rng.normal(size=s.sys_d.n)))]
        for kind, (phi, psi) in zip(("óptimo", "CG", "aleatorio"), trials):
            B = bounds(p, s.mesh, cq, phi, psi)
            G = gap_value(p, s.mesh, cq.primary, phi, psi, exact_trace=B.dg_L != 0.0)
            err = abs(B.gap - G) / max(1.0, abs(B.U))
            worst = max(worst, err)
            rows.append({"case": p.name, "trial": kind, "gap": B.gap, "err": err})
    return (Verdict("C2a", "Identidad de la brecha U - L = (1/8pi) int |D + eps grad phi|^2/eps", f"error relativo máx {worst:.1e} "
                    f"({len(rows)} pares: óptimos, iterados de CG, aleatorios; PB, S1b, S2, S3a, S4)",
                    "<= 1e-10 max(1, |U|) con la misma cuadratura", worst <= 1e-10, {"rows": rows}), {"rows": rows})
