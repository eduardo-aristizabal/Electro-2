r"""Discretización dual 2D con función de corriente y fronteras generales (Sec. 2.3).

$\mathbf D_h=\mathbf D_p+\mathrm{rot}\,\psi_h$, $\psi_h\in Q1$, con $\nabla\cdot\mathbf D_h=4\pi\rho$ para CUALQUIER $\psi_h$.
$$U(\psi)=\frac{c_0+2f^\top\psi+\psi^\top K'\psi}{8\pi}+\frac1{4\pi}\Big(\ell^\top\psi+\int_{\Gamma_D}g_{\rm dir}\,\mathbf D_p\cdot\mathbf n\,ds\Big),$$
$K'_{ab}=\int\varepsilon^{-1}\nabla N_a\cdot\nabla N_b$, $f_a=\int\varepsilon^{-1}\mathbf D_p\cdot\mathrm{rot}\,N_a$, $c_0=\int|\mathbf D_p|^2/\varepsilon$,
$\ell_a=\int_{\Gamma_D}g_{\rm dir}\,\partial_\tau N_a\,ds$ (arista por arista, sin integrar por partes).
Mínimo: $K'\psi=-(f+\ell)$.

Restricciones: en cada componente conexa de $\overline{\Gamma_N}$ ($\sigma_b=\mathbf D_p\cdot\mathbf n=0$) $\psi$ es
constante: todos sus nodos se atan a un dof maestro; la primera componente se fija a 0 (gauge) y
las demás son grados de libertad (su valor óptimo es el flujo total entre componentes). Si
$\Gamma_N=\varnothing$ se fija $\psi_0=0$. Todo ello va en la prolongación $\psi=Px$.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from ..problems.boundary import Dirichlet, Side, outward_normal, side_points
from ..problems.problem import Problem
from ..quadrature.gauss import Quadrature2D, gauss_legendre_01
from ..solvers.base import EIGHT_PI, LinearSystem
from .assemble2d import eval_q1, load_rot, stiffness
from .mesh2d import Mesh2D

FOUR_PI = 4.0 * np.pi


@dataclass(frozen=True)
class EdgeSamples:
    r"""Puntos de Gauss de las aristas de un lado: (n, P) en el sentido de $\tau$."""

    side: Side
    x: NDArray
    y: NDArray
    w: NDArray     # pesos físicos (n, P)
    nodes: NDArray  # (n+1,) nodos del lado en el sentido de tau


def edge_samples(mesh: Mesh2D, side: Side, order: int) -> EdgeSamples:
    r = gauss_legendre_01(order)
    t = (np.arange(mesh.n)[:, None] + r.t[None]) * mesh.h
    x, y = side_points(side, t)
    return EdgeSamples(side, x, y, np.broadcast_to(r.w * mesh.h, t.shape), mesh.side_nodes(side))


def _dirichlet_edges(problem: Problem, mesh: Mesh2D, order: int) -> list[tuple[EdgeSamples, NDArray]]:
    out = []
    for s in problem.bc.dirichlet_sides():
        bc = problem.bc.side(s)
        assert isinstance(bc, Dirichlet)
        e = edge_samples(mesh, s, order)
        out.append((e, bc.g(e.x, e.y)))
    return out


def stream_prolongation(problem: Problem, mesh: Mesh2D) -> sp.csr_matrix:
    owner = np.arange(mesh.n_nodes)
    comps = problem.bc.neumann_components()
    for comp in comps:
        nodes = np.unique(np.concatenate([mesh.side_nodes(s) for s in comp]))
        owner[nodes] = nodes[0]
    fixed = (np.unique(np.concatenate([mesh.side_nodes(s) for s in comps[0]])) if comps else np.array([0]))
    owner[np.isin(owner, owner[fixed])] = -1
    masters = np.unique(owner[owner >= 0])
    col = np.searchsorted(masters, owner)
    keep = owner >= 0
    rows = np.flatnonzero(keep)
    return sp.csr_matrix((np.ones(rows.size), (rows, col[keep])), shape=(mesh.n_nodes, masters.size))


def dual_system(problem: Problem, mesh: Mesh2D, quad: Quadrature2D, edge_order: int = 12) -> LinearSystem:
    eps = problem.dielectric
    Dp = problem.charge.particular_flux
    Kp = stiffness(mesh, quad, lambda X, Y: 1.0 / eps(X, Y))

    def dp_over_eps(X: NDArray, Y: NDArray) -> tuple[NDArray, NDArray]:
        e = eps(X, Y)
        dx, dy = Dp(X, Y)
        return dx / e, dy / e

    f = load_rot(mesh, quad, dp_over_eps)
    c0 = 0.0
    for b in quad.blocks:
        X, Y = quad.points(b)
        dx, dy = Dp(X, Y)
        c0 += float(np.sum(quad.weights(b) * (dx**2 + dy**2) / eps(X, Y)))
    ell = np.zeros(mesh.n_nodes)
    bd0 = 0.0
    for e, g in _dirichlet_edges(problem, mesh, edge_order):
        gi = np.sum(e.w * g, axis=1) / mesh.h  # (1/h) int_edge g ds, arista k: nodos k -> k+1
        np.add.at(ell, e.nodes[1:], gi)
        np.add.at(ell, e.nodes[:-1], -gi)
        nx, ny = outward_normal(e.side)
        dx, dy = Dp(e.x, e.y)
        bd0 += float(np.sum(e.w * g * (dx * nx + dy * ny)))
    P = stream_prolongation(problem, mesh)
    K = (P.T @ Kp @ P).tocsr()
    return LinearSystem(K, -(P.T @ (f + ell)), P, np.zeros(mesh.n_nodes), "dual", (c0 + 2 * bd0) / EIGHT_PI, -1)


def flux_field(problem: Problem, mesh: Mesh2D, quad: Quadrature2D, b, psi: NDArray) -> tuple[NDArray, NDArray]:
    r"""$\mathbf D_h=\mathbf D_p+(\partial_y\psi_h,-\partial_x\psi_h)$ en los puntos del bloque."""
    X, Y = quad.points(b)
    _, sx, sy = eval_q1(mesh, quad, b, psi)
    dx, dy = problem.charge.particular_flux(X, Y)
    return dx + sy, dy - sx


def upper_value(problem: Problem, mesh: Mesh2D, quad: Quadrature2D, psi: NDArray, edge_order: int = 16) -> float:
    r"""$U[\mathbf D_h]=\int\frac{|\mathbf D_h|^2}{8\pi\varepsilon}+\frac1{4\pi}\int_{\Gamma_D}g_{\rm dir}(\mathbf D_p\cdot\mathbf n+\partial_\tau\psi_h)\,ds$."""
    return upper_terms(problem, mesh, quad, psi, edge_order)[0]


def upper_terms(problem: Problem, mesh: Mesh2D, quad: Quadrature2D, psi: NDArray, edge_order: int = 16
                ) -> tuple[float, float]:
    """(U, suma de |términos|) para el piso de redondeo."""
    total, absum = 0.0, 0.0
    for b in quad.blocks:
        X, Y = quad.points(b)
        dx, dy = flux_field(problem, mesh, quad, b, psi)
        t = quad.weights(b) * (dx**2 + dy**2) / (EIGHT_PI * problem.dielectric(X, Y))
        total += float(np.sum(t))
        absum += float(np.sum(np.abs(t)))
    for e, g in _dirichlet_edges(problem, mesh, edge_order):
        nx, ny = outward_normal(e.side)
        dx, dy = problem.charge.particular_flux(e.x, e.y)
        dtau = (psi[e.nodes[1:]] - psi[e.nodes[:-1]]) / mesh.h  # exacta: psi_h es lineal en la arista
        t = e.w * g * (dx * nx + dy * ny + dtau[:, None]) / FOUR_PI
        total += float(np.sum(t))
        absum += float(np.sum(np.abs(t)))
    return total, absum
