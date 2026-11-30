r"""Certificación: posprocesado independiente del solver (Sec. 2.5).

Cualquier $\varphi_h$ admisible da $L[\varphi_h]\le\mathcal E_*$ y cualquier $\psi_h$ da $U[\mathbf D_h]\ge\mathcal E_*$.
Las integrales se evalúan con DOS cuadraturas independientes de la de resolución (por defecto
Gauss 12 / nivel 6 y Gauss 16 / nivel 7); $\delta_q=|\text{diferencia}|$ y el certificado es
$$L-\delta_q^L\le\mathcal E_*\le U+\delta_q^U .$$
A $\delta_q$ se le suma un piso de redondeo $64u\sum_i|w_if_i|$ (desviación D-E3-1: sin él, un intervalo
degenerado como el de S2 alineado no contiene el valor exacto por $10^{-17}$).

Dato de Dirichlet no bilineal (decisión R2): $\varphi_h|_{\Gamma_D}=I_hg\neq g$. Se certifica con
$\tilde\varphi=\varphi_h+\mathcal R_h(g-I_hg)$, $\mathcal R_h e=\sum_{\rm lados}e(t)\,(1-d/h)_+$ ($t$ coordenada
tangencial, $d$ distancia al lado), que es $H^1$ y tiene traza exacta $g$; se reporta
$\delta_g=L[\tilde\varphi]-L[\varphi_h]$.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..problems.boundary import Dirichlet, Side, side_points
from ..problems.problem import Problem
from ..quadrature.gauss import Quadrature2D, build_quadrature
from ..solvers.base import EIGHT_PI, LinearSystem, Trace
from .assemble2d import eval_q1
from .dual_stream import flux_field, upper_terms
from .mesh2d import Mesh2D

_COMPLEX_STEP = 1e-30
# Piso de redondeo de una suma en coma flotante: |fl(sum) - sum| <= ~ N u sum|t_i|; con suma por
# bloques/pares NumPy el factor efectivo es pequeño. Se usa 64 u sum|t_i| (u = 2^-53).
ROUNDOFF = 64 * np.finfo(float).eps / 2
# (t, d) como funciones lineales de (x, y): t = t0 + tx x + ty y, d = d0 + dx x + dy y
_SIDE_FRAME: dict[Side, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "bottom": ((0, 1, 0), (0, 0, 1)), "right": ((0, 0, 1), (1, -1, 0)),
    "top": ((1, -1, 0), (1, 0, -1)), "left": ((1, 0, -1), (0, 1, 0)),
}


@dataclass(frozen=True)
class Bounds:
    L: float
    U: float
    dq_L: float
    dq_U: float
    k: int = 0
    seconds: float = 0.0
    dg_L: float = 0.0  # corrección por dato de Dirichlet (R2); ya incluida en L

    @property
    def gap(self) -> float:
        return self.U - self.L

    @property
    def gap_cert(self) -> float:
        return self.U - self.L + self.dq_L + self.dq_U

    def contains(self, value: float) -> bool:
        return self.L - self.dq_L <= value <= self.U + self.dq_U


@dataclass(frozen=True)
class CertQuadrature:
    primary: Quadrature2D
    secondary: Quadrature2D
    edge_orders: tuple[int, int] = (16, 24)


def cert_quadrature(problem: Problem, n: int, orders: tuple[int, int] = (12, 16),
                    levels: tuple[int, int] = (6, 7)) -> CertQuadrature:
    itf = problem.dielectric.interface()
    return CertQuadrature(build_quadrature(n, orders[0], itf, levels[0]), build_quadrature(n, orders[1], itf, levels[1]))


def trace_correction(problem: Problem, mesh: Mesh2D, X: NDArray, Y: NDArray, phi: NDArray
                     ) -> tuple[NDArray, NDArray, NDArray]:
    r"""$\mathcal R_h(g-I_hg)$ y su gradiente en (X, Y)."""
    val, gx, gy = np.zeros_like(X), np.zeros_like(X), np.zeros_like(X)
    tn = np.arange(mesh.n + 1) * mesh.h
    for s in problem.bc.dirichlet_sides():
        g = problem.bc.side(s).g  # type: ignore[union-attr]
        (t0, tx, ty), (d0, dx, dy) = _SIDE_FRAME[s]
        t, d = t0 + tx * X + ty * Y, d0 + dx * X + dy * Y
        mask = d < mesh.h
        if not mask.any():
            continue
        tm, dm = t[mask], d[mask]
        gn = phi[mesh.side_nodes(s)]
        e = g(*side_points(s, tm)) - np.interp(tm, tn, gn)
        dgdt = np.imag(g(*side_points(s, tm + 1j * _COMPLEX_STEP))) / _COMPLEX_STEP
        slope = np.diff(gn)[np.minimum((tm / mesh.h).astype(int), mesh.n - 1)] / mesh.h
        dedt = dgdt - slope
        ramp = 1.0 - dm / mesh.h
        val[mask] += e * ramp
        gx[mask] += dedt * ramp * tx - e / mesh.h * dx
        gy[mask] += dedt * ramp * ty - e / mesh.h * dy
    return val, gx, gy


def lower_value(problem: Problem, mesh: Mesh2D, quad: Quadrature2D, phi: NDArray, exact_trace: bool = False) -> float:
    r"""$L=\int[\rho\varphi-\varepsilon|\nabla\varphi|^2/8\pi]$ ($\sigma_b=0$); con `exact_trace`, sobre $\tilde\varphi$."""
    return _lower(problem, mesh, quad, phi, exact_trace)[0]


def _lower(problem: Problem, mesh: Mesh2D, quad: Quadrature2D, phi: NDArray, exact_trace: bool) -> tuple[float, float]:
    total, absum = 0.0, 0.0
    for b in quad.blocks:
        X, Y = quad.points(b)
        v, vx, vy = eval_q1(mesh, quad, b, phi)
        if exact_trace:
            cv, cx, cy = trace_correction(problem, mesh, X, Y, phi)
            v, vx, vy = v + cv, vx + cx, vy + cy
        w = quad.weights(b)
        a, c = problem.charge.density(X, Y) * v, problem.dielectric(X, Y) * (vx**2 + vy**2) / EIGHT_PI
        total += float(np.sum(w * (a - c)))
        absum += float(np.sum(np.abs(w) * (np.abs(a) + c)))
    return total, absum


def gap_value(problem: Problem, mesh: Mesh2D, quad: Quadrature2D, phi: NDArray, psi: NDArray,
              exact_trace: bool = False) -> float:
    r"""$\frac1{8\pi}\int|\mathbf D_h+\varepsilon\nabla\varphi|^2/\varepsilon$ (identidad de la brecha)."""
    total = 0.0
    for b in quad.blocks:
        X, Y = quad.points(b)
        _, vx, vy = eval_q1(mesh, quad, b, phi)
        if exact_trace:
            _, cx, cy = trace_correction(problem, mesh, X, Y, phi)
            vx, vy = vx + cx, vy + cy
        e = problem.dielectric(X, Y)
        dx, dy = flux_field(problem, mesh, quad, b, psi)
        total += float(np.sum(quad.weights(b) * ((dx + e * vx) ** 2 + (dy + e * vy) ** 2) / (EIGHT_PI * e)))
    return total


def gap_indicator(problem: Problem, mesh: Mesh2D, quad: Quadrature2D, phi: NDArray, psi: NDArray) -> NDArray:
    """Indicador local por elemento (n*n,): la contribución de cada celda a la brecha."""
    out = np.zeros(mesh.n_elems)
    for b in quad.blocks:
        X, Y = quad.points(b)
        _, vx, vy = eval_q1(mesh, quad, b, phi)
        e = problem.dielectric(X, Y)
        dx, dy = flux_field(problem, mesh, quad, b, psi)
        r = quad.weights(b) * ((dx + e * vx) ** 2 + (dy + e * vy) ** 2) / (EIGHT_PI * e)
        out += np.bincount(b.elem, weights=r.sum(axis=1), minlength=mesh.n_elems)
    return out


def bounds(problem: Problem, mesh: Mesh2D, cq: CertQuadrature, phi: NDArray, psi: NDArray, k: int = 0,
           seconds: float = 0.0, exact_trace: bool | None = None) -> Bounds:
    if exact_trace is None:
        exact_trace = needs_exact_trace(problem)
    (L1, aL), (L2, _) = (_lower(problem, mesh, q, phi, exact_trace) for q in (cq.primary, cq.secondary))
    (U1, aU), (U2, _) = (upper_terms(problem, mesh, q, psi, e) for q, e in zip((cq.primary, cq.secondary), cq.edge_orders))
    dg = L1 - lower_value(problem, mesh, cq.primary, phi, False) if exact_trace else 0.0
    return Bounds(L1, U1, abs(L1 - L2) + ROUNDOFF * aL, abs(U1 - U2) + ROUNDOFF * aU, k, seconds, dg)


def needs_exact_trace(problem: Problem) -> bool:
    """El dato de Dirichlet no es bilineal por tramos (todo lo que no es constante)."""
    from ..problems.cases import CylinderField
    return any(isinstance(problem.bc.side(s).g, CylinderField) for s in problem.bc.dirichlet_sides())  # type: ignore[union-attr]


def certify(problem: Problem, mesh: Mesh2D, cq: CertQuadrature, sys_p: LinearSystem, trace_p: Trace,
            sys_d: LinearSystem, trace_d: Trace) -> list[Bounds]:
    """Cotas certificadas para cada par de iterados registrados (se rellena con el último del más corto)."""
    k = max(len(trace_p.iterates), len(trace_d.iterates))
    out = []
    for i in range(k):
        ip, id_ = min(i, len(trace_p.iterates) - 1), min(i, len(trace_d.iterates) - 1)
        out.append(bounds(problem, mesh, cq, sys_p.expand(trace_p.iterates[ip]), sys_d.expand(trace_d.iterates[id_]),
                          int(max(trace_p.iters[ip], trace_d.iters[id_])), float(trace_p.seconds[ip] + trace_d.seconds[id_])))
    return out
