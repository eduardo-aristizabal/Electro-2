r"""Medidas de C8′ (magnético), C9 (3D) y C10 (flujos equilibrados) — Sec. 4."""
from __future__ import annotations

from typing import Any

import numpy as np

from ..magnetostatics import MagneticProblem, magnetic_bounds
from ..problems import cases
from .fits import loglog_slope
from .metrics import Verdict


def c8(ns: tuple[int, ...] = (16, 32, 64, 128)) -> tuple[Verdict, dict[str, Any]]:
    mp = MagneticProblem(cases.magnetic_current())
    rows = []
    for n in ns:
        mb = magnetic_bounds(mp, n)
        B = mb.solved.bounds
        rows.append({"n": n, "W_lower": mb.W_lower, "W_upper": mb.W_upper, "E_A": mb.E_A, "E_B": mb.E_B,
                     "iso_A": abs(mb.E_A + B.L), "iso_B": abs(mb.E_B + B.U),
                     "gap_id": abs((mb.E_A - mb.E_B) - mb.gap_identity), "gap": mb.W_upper - mb.W_lower})
    ref_lo, ref_hi = rows[-1]["W_lower"], rows[-1]["W_upper"]
    bracket = all(r["W_lower"] <= ref_hi and r["W_upper"] >= ref_lo for r in rows)
    iso = max(max(r["iso_A"], r["iso_B"]) for r in rows)
    gid = max(r["gap_id"] / max(1.0, abs(r["E_B"])) for r in rows)
    fit = loglog_slope(1 / np.array(ns, float), [r["gap"] for r in rows])
    ok = bracket and iso <= 1e-12 and gid <= 1e-10 and fit.within(1.8, 2.2)
    return (Verdict("C8'", "Dualidad magnética: mismas cotas con papeles invertidos (mín en A, máx en B)",
                    f"W_mag en [{rows[-1]['W_lower']:.6f}, {rows[-1]['W_upper']:.6f}] (n={ns[-1]}); isomorfismo {iso:.1e}; "
                    f"identidad {gid:.1e}; pendiente {fit}",
                    "-E[A_h] <= W <= int B_h^2/8pi; E[A_h] = -L a 1e-12; identidad a 1e-10; pendiente en [1.8, 2.2]",
                    ok, {"rows": rows}), {"rows": rows, "fit": fit})


# ------------------------------------------------------------------------------------------- C9
def bounds_3d(problem, n: int, solve_order: int = 4, orders: tuple[int, int] = (8, 10)):
    """Resuelve (primal directo; dual árbol–coárbol + PCG) y certifica con dos órdenes; también el gauge singular."""
    from ..fem.certify import ROUNDOFF
    from ..fem.dual_vector import Bounds3D, cell_flux_defect, solve_dual_3d, upper_value_3d
    from ..fem.mesh3d import Mesh3D, lower_value_3d, primal_system_3d, quad3d
    from ..solvers.direct import solve_direct
    m, qs = Mesh3D(n), quad3d(solve_order)
    phi = solve_direct(primal_system_3d(problem, m, qs))
    a_tree, a_sing = solve_dual_3d(problem, m, qs, "tree"), solve_dual_3d(problem, m, qs, "singular")
    (L1, aL), (L2, _) = (lower_value_3d(problem, m, quad3d(o), phi) for o in orders)
    (U1, aU), (U2, _) = (upper_value_3d(problem, m, quad3d(o), a_tree) for o in orders)
    U_sing = upper_value_3d(problem, m, quad3d(orders[0]), a_sing)[0]
    B = Bounds3D(L1, U1, abs(L1 - L2) + ROUNDOFF * aL, abs(U1 - U2) + ROUNDOFF * aU)
    return {"n": n, "bounds": B, "gauge_rel": abs(U1 - U_sing) / abs(U1), "div": float(cell_flux_defect(problem, m, a_tree).max()),
            "phi": phi, "a": a_tree, "mesh": m}


def c9(ns: tuple[int, ...] = (4, 8, 12, 16), n_prop: int = 8, n_random: int = 50) -> tuple[Verdict, dict[str, Any]]:
    from ..fem.dual_vector import upper_value_3d
    from ..fem.mesh3d import lower_value_3d, quad3d
    from ..fem.nedelec3d import EdgeSpace
    W = cases.W_3DA
    res = {mk().name: [bounds_3d(mk(), n) for n in ns] for mk in (cases.case_3d_a, cases.case_3d_b)}
    div = max(r["div"] for rows in res.values() for r in rows)
    gauge = max(r["gauge_rel"] for rows in res.values() for r in rows)
    a_rows = res["3D-a"]
    contains = all(r["bounds"].contains(W) for r in a_rows)
    fit = loglog_slope(1 / np.array(ns, float), [r["bounds"].gap for r in a_rows])
    # propiedad: vectores aleatorios (amplitudes log-uniformes) contra la referencia (W o el intervalo más fino)
    rng = np.random.default_rng(9)
    viol = 0
    for name, mk in (("3D-a", cases.case_3d_a), ("3D-b", cases.case_3d_b)):
        lo, hi = (W, W) if name == "3D-a" else (res[name][-1]["bounds"].L, res[name][-1]["bounds"].U)
        m = next(r["mesh"] for r in res[name] if r["n"] == n_prop)
        q = quad3d(8)
        for _ in range(n_random):
            amp = 10 ** rng.uniform(-3, 3, 2)
            phi = np.where(m.interior, amp[0] * rng.normal(size=m.n_nodes), 0.0)
            a = amp[1] * rng.normal(size=EdgeSpace(m).n_edges)
            viol += (lower_value_3d(mk(), m, q, phi)[0] > hi) + (upper_value_3d(mk(), m, q, a)[0] < lo)
    ok = div <= 1e-9 and contains and fit.within(1.7, 2.3) and viol == 0 and gauge <= 1e-8
    rows = {k: [{"n": r["n"], "L": r["bounds"].L, "U": r["bounds"].U, "gap": r["bounds"].gap, "dq_L": r["bounds"].dq_L,
                 "dq_U": r["bounds"].dq_U, "div": r["div"], "gauge_rel": r["gauge_rel"]} for r in v] for k, v in res.items()}
    return (Verdict("C9", "Sándwich 3D con potencial vector (Nédélec, gauge)",
                    f"div máx {div:.1e}; 3D-a contiene 3pi/64: {contains}, pendiente {fit}; violaciones {viol}/{4 * n_random}; "
                    f"gauge {gauge:.1e}", "div <= 1e-9 por celda; L <= 3pi/64 <= U; pendiente en [1.7, 2.3]; 0 violaciones; gauge <= 1e-8",
                    ok, {"rows": rows, "violations": viol}), {"rows": rows, "fit": fit})


# ------------------------------------------------------------------------------------------ C10
def manufactured_energy(problem, order: int = 200) -> float:
    r"""$W=\tfrac12\int\rho\varphi$ con $\varphi=\sin\pi x\sin\pi y$ por Gauss–Legendre global (independiente)."""
    from ..quadrature.gauss import gauss_legendre_01
    r = gauss_legendre_01(order)
    X, Y = np.meshgrid(r.t, r.t, indexing="ij")
    return float(0.5 * np.sum(np.outer(r.w, r.w) * problem.charge.density(X, Y) * cases.exact_s1(X, Y)))


def c10(ns: tuple[int, ...] = (16, 32, 64)) -> tuple[Verdict, dict[str, Any]]:
    from ..fem.equilibrated import estimate, global_flux, local_flux
    from ..quadrature.gauss import build_quadrature
    from .runner import certified_direct
    rows, ok = [], True
    for mk in (cases.s1a, cases.c10_perturbed):
        W = manufactured_energy(mk())
        for n in ns:
            s = certified_direct(mk(), n)
            q12, q6 = build_quadrature(n, 12), build_quadrature(n, 6)
            L = s.bounds.L
            row = {"case": mk().name, "n": n, "W": W, "L": L, "stream_index": (s.bounds.U - L) / (W - L)}
            for name, F in (("global", global_flux(s.problem, s.mesh, q12)), ("local", local_flux(s.problem, s.mesh, q6, s.phi))):
                e = estimate(s.problem, s.mesh, q12, s.phi, F, L)
                idx = (e.U_eq - L) / (W - L)
                row |= {f"{name}_Ueq": e.U_eq, f"{name}_index": idx, f"{name}_div": e.div_residual,
                        f"{name}_etaF": e.eta_F, f"{name}_osc": e.eta_osc}
                ok &= e.div_residual <= 1e-10 and e.U_eq >= W and 1 <= idx <= 4
            rows.append(row)
    worst = max(max(r["global_div"], r["local_div"]) for r in rows)
    idx = [(r["global_index"], r["local_index"]) for r in rows]
    return (Verdict("C10", "Flujos equilibrados (global y local) dan cota superior",
                    f"div máx {worst:.1e}; U_eq >= W en {sum(r['global_Ueq'] >= r['W'] and r['local_Ueq'] >= r['W'] for r in rows)}/{len(rows)}; "
                    f"índices global/local en [{min(min(i) for i in idx):.2f}, {max(max(i) for i in idx):.2f}] "
                    f"(función de corriente: {min(r['stream_index'] for r in rows):.2f}–{max(r['stream_index'] for r in rows):.2f})",
                    "||div sigma - Pi0 f||_inf <= 1e-10; U_eq >= W; índice en [1, 4]", bool(ok), {"rows": rows}),
            {"rows": rows})
