r"""Medidas y veredictos de las aplicaciones C12–C14 (umbrales literales de docs/PLAN_APLICACIONES.md, registrados
antes de medir). Cada función devuelve `(Verdict, datos)`; los datos alimentan las figuras 17–22.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from .. import theory as T
from ..fem.assemble2d import eval_at
from ..fem.forces import charge_force
from ..fem.mesh2d import Mesh2D
from ..fem.primal import primal_system
from ..problems import cases
from ..problems.problem import Problem
from ..quadrature.gauss import build_quadrature
from ..solvers.direct import solve_direct
from .fits import loglog_slope
from .metrics import Verdict
from .runner import Solved, certified_direct


def eps_eff_row(s: Solved, V: float = 1.0) -> dict[str, float]:
    r"""Intervalo de $\varepsilon_{\rm eff}$ sin y con el margen $\delta_q$."""
    B = s.bounds
    lo, hi = cases.eps_eff_interval(B.L, B.U, V)
    lo_c, hi_c = cases.eps_eff_interval(B.L - B.dq_L, B.U + B.dq_U, V)
    return {"n": s.mesh.n, "L": B.L, "U": B.U, "gap": B.gap, "eps_lo": lo, "eps_hi": hi, "eps_lo_c": lo_c,
            "eps_hi_c": hi_c, "rel_width": (hi - lo) / (0.5 * (hi + lo)), "t": s.solve_seconds + s.certify_seconds}


# ------------------------------------------------------------------------------------------- C12
def c12(cs: tuple[float, ...] = (2.0, 10.0, 100.0), Ns: tuple[int, ...] = (2, 4),
        ns: tuple[int, ...] = (32, 64, 128, 256)) -> tuple[Verdict, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for c in cs:
        for N in Ns:
            for n in ns:
                r = eps_eff_row(certified_direct(cases.checkerboard(N, c), n))
                rows.append(r | {"c": c, "N": N, "exact": np.sqrt(c), "contains": r["eps_lo_c"] <= np.sqrt(c) <= r["eps_hi_c"]})
    ok_a = all(r["contains"] for r in rows)
    fits, ok_b = {}, True
    for c in (2.0, 10.0):
        sel = [r for r in rows if r["c"] == c and r["N"] == 2 and r["n"] in (64, 128, 256)]
        fit = loglog_slope([1 / r["n"] for r in sel], [r["rel_width"] for r in sel])
        lam = T.lambda_checkerboard(c)
        fits[c] = (fit, 2 * lam)
        ok_b &= fit.within(2 * lam - 0.2, 2 * lam + 0.2)
    n_in = sum(r["contains"] for r in rows)
    msg = (f"contiene sqrt(c) en {n_in}/{len(rows)}; "
           + "; ".join(f"c={c:g}: pendiente {f} vs 2λ={p:.3f}" for c, (f, p) in fits.items()))
    return (Verdict("C12", "Tablero: el intervalo de eps_eff contiene sqrt(eps1 eps2) y converge con el orden del cruce", msg,
                    "contiene sqrt(c) en las 24 configuraciones; N=2, n=64-256: pendiente en 2λ_cb(c) ± 0.2 (c=2, 10)",
                    ok_a and ok_b, {"rows": rows, "ok": [ok_a, ok_b]}),
            {"rows": rows, "fits": fits})


def disk_sweep(fs: NDArray, c: float = 10.0, n: int = 192) -> list[dict[str, float]]:
    """Demostración sin veredicto: eps_eff certificado del arreglo 3x3 de discos frente a la fracción f."""
    return [eps_eff_row(certified_direct(cases.disk_array(float(f), c), n)) | {"f": float(f)} for f in fs]


# ------------------------------------------------------------------------------------------- C13
IMAGE_DS = (0.06, 0.08, 0.10, 0.12, 0.15, 0.20)
IMAGE_EPS = (2.0, 4.0, 10.0)


def primal_field(p: Problem, n: int) -> tuple[Mesh2D, NDArray]:
    m = Mesh2D(n)
    return m, solve_direct(primal_system(p, m, build_quadrature(n, 6, p.dielectric.interface(), 3)))


def normal_force(eps: float, d: float, side: str, n: int) -> float:
    r"""$F_\perp$ (positiva = alejándose de la interfaz) con la cuadratura de certificación (Gauss 12)."""
    p = cases.image_charge(eps, d, side)
    m, phi = primal_field(p, n)
    _, fy = charge_force(m, build_quadrature(n, 12, p.dielectric.interface(), 6), phi, p.charge)
    return fy if side == "vacuum" else -fy


def fit_singular(ds: NDArray, dF: NDArray, sigma: float) -> NDArray:
    r"""Mínimos cuadrados de $\Delta F=A\,(1-e^{-d^2/\sigma^2})/d+B+Cd$; devuelve $(A,B,C)$."""
    M = np.stack([T.gaussian_image_factor(ds, sigma) / ds, np.ones_like(ds), ds], axis=1)
    return np.linalg.lstsq(M, dF, rcond=None)[0]


def refraction_errors(n: int = 192, eps: float = 4.0, d: float = 0.10) -> dict[str, NDArray]:
    r"""$\tan\theta_{\rm vac}/\tan\theta_{\rm diel}$ frente a $1/\varepsilon$ en los puntos medios de las aristas de $y=\tfrac12$."""
    p = cases.image_charge(eps, d, "vacuum")
    m, phi = primal_field(p, n)
    x = (np.arange(n) + 0.5) / n
    x = x[np.abs(x - 0.5) >= 0.05]
    y = cases.INTERFACE_Y
    _, gx_u, gy_u = eval_at(m, phi, x, np.full_like(x, y))                 # elemento superior (vacío)
    _, gx_d, gy_d = eval_at(m, phi, x, np.full_like(x, y - 1e-12))         # elemento inferior (dieléctrico)
    ratio = (np.abs(gx_u) / np.abs(gy_u)) / (np.abs(gx_d) / np.abs(gy_d))
    return {"x": x, "ratio": ratio, "rel_err": np.abs(ratio * eps - 1.0), "Et_jump": np.abs(gx_u - gx_d)}


def c13(n: int = 192, ds: tuple[float, ...] = IMAGE_DS, epss: tuple[float, ...] = IMAGE_EPS) -> tuple[Verdict, dict[str, Any]]:
    d = np.array(ds)
    F1 = np.array([normal_force(1.0, dd, "vacuum", n) for dd in d])  # caja con medio uniforme (paredes)
    out, ok_a = {}, True
    for eps in epss:
        for side in ("vacuum", "medium"):
            e1, e2 = (1.0, eps) if side == "vacuum" else (eps, 1.0)
            F = np.array([normal_force(eps, dd, side, n) for dd in d])
            dF = F - F1 / e1
            A, B, C = fit_singular(d, dF, cases.IMAGE_SIGMA)
            A_th = T.image_force_amplitude(e1, e2)
            err = abs(A - A_th) / abs(A_th)
            ok_a &= err <= 0.05
            out[(eps, side)] = {"F": F, "dF": dF, "A": A, "B": B, "C": C, "A_th": A_th, "rel_err": err}
    refr = refraction_errors(n)
    med = float(np.median(refr["rel_err"]))
    ok_b = med <= 0.05
    msg = ("; ".join(f"eps={e:g} {'vac→med' if s == 'vacuum' else 'med→vac'}: A={r['A']:.4f} vs {r['A_th']:.4f} ({r['rel_err']:.1%})"
                     for (e, s), r in out.items()) + f"; refracción: mediana {med:.2%}")
    return (Verdict("C13", "Carga frente a interfaz: coeficiente de imagen A y ley de refracción", msg,
                    "|A_fit - A_th| <= 5 % |A_th| en los 6 casos; mediana del error de tan θ1/tan θ2 <= 5 % (eps=4, d=0.10)",
                    ok_a and ok_b, {"fits": {f"{e:g}-{s}": r for (e, s), r in out.items()}, "refraction_median": med,
                                    "ok": [ok_a, ok_b]}),
            {"d": d, "F1": F1, "cases": out, "refraction": refr})


def image_energy_band(eps: float = 4.0, ds: tuple[float, ...] = IMAGE_DS, n: int = 192) -> list[dict[str, float]]:
    """Demostración: banda certificada de W(d) y cotas secantes certificadas de la fuerza (vacío frente a eps)."""
    rows = []
    for dd in ds:
        B = certified_direct(cases.image_charge(eps, dd, "vacuum"), n).bounds
        rows.append({"d": dd, "L": B.L - B.dq_L, "U": B.U + B.dq_U})
    for a, b in zip(rows[:-1], rows[1:]):
        h = b["d"] - a["d"]
        a["F_sec_lo"], a["F_sec_hi"] = (a["L"] - b["U"]) / h, (a["U"] - b["L"]) / h
    return rows


# ------------------------------------------------------------------------------------------- C14
def c14(cs: tuple[float, ...] = (1.0, 4.0, 16.0, 100.0), ns: tuple[int, ...] = (16, 32, 64, 128, 256)
        ) -> tuple[Verdict, dict[str, Any]]:
    rows: dict[float, list[dict[str, float]]] = {}
    keep: dict[float, Solved] = {}
    for c in cs:
        rows[c] = []
        for n in ns:
            s = certified_direct(cases.square_inclusion(c), n)
            B = s.bounds
            rows[c].append({"n": n, "L": B.L, "U": B.U, "gap": B.gap, "dq_L": B.dq_L, "dq_U": B.dq_U})
            if n == ns[-1]:
                keep[c] = s
    fits, ok_a = {}, True
    for c in (x for x in cs if x != 1.0):
        sel = [r for r in rows[c] if r["n"] in (64, 128, 256)]
        fit = loglog_slope([1 / r["n"] for r in sel], [r["gap"] for r in sel])
        lam = T.lambda_corner(c)
        fits[c] = (fit, 2 * lam)
        ok_a &= fit.within(2 * lam - 0.15, 2 * lam + 0.15)
    ok_b = all(r["gap"] <= 1e-10 * max(1.0, abs(r["U"])) for r in rows.get(1.0, []))
    gmax = max((r["gap"] for r in rows.get(1.0, [])), default=float("nan"))
    msg = "; ".join(f"c={c:g}: pendiente {f} vs 2λ={p:.3f}" for c, (f, p) in fits.items()) + f"; c=1: brecha máx {gmax:.1e}"
    return (Verdict("C14", "Esquinas: la brecha converge como h^(2λ(c)) (Meixner); c=1 exacto", msg,
                    "n=64-256: pendiente en 2λ(c) ± 0.15 (c=4, 16, 100); c=1: U-L <= 1e-10 max(1,|U|)",
                    ok_a and ok_b, {"rows": rows, "ok": [ok_a, ok_b]}),
            {"rows": rows, "fits": fits, "solved": keep})


def polarization_energy(cs: tuple[float, ...] = (2.0, 4.0, 10.0, 16.0, 100.0), n: int = 128) -> list[dict[str, float]]:
    r"""Demostración: $\Delta\mathcal E=\mathcal E_*(c)-\mathcal E_*(1)$ certificado para el cuadrado y el disco de igual área."""
    base = certified_direct(cases.square_inclusion(1.0), n).bounds  # c=1: solución exacta, intervalo degenerado
    out = []
    for c in cs:
        row: dict[str, float] = {"c": c}
        for key, p in (("sq", cases.square_inclusion(c)), ("disk", cases.disk_inclusion(c))):
            B = certified_direct(p, n).bounds
            row[f"{key}_lo"] = B.L - B.dq_L - (base.U + base.dq_U)
            row[f"{key}_hi"] = B.U + B.dq_U - (base.L - base.dq_L)
        out.append(row)
    return out
