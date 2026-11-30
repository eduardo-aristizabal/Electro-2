r"""Dual 3D con potencial vector: $\mathbf D_h=\mathbf D_p+\nabla\times\mathbf A_h$, $\mathbf A_h$ de Nédélec (Sec. 2.7).

$K'_{ab}=\int\varepsilon^{-1}(\nabla\times\mathbf N_a)\cdot(\nabla\times\mathbf N_b)$, $g_a=\int\varepsilon^{-1}\mathbf D_p\cdot\nabla\times\mathbf N_a$,
$U=\frac1{8\pi}(c_0+2g^\top a+a^\top K'a)$, mínimo en $K'a=-g$. Dirichlet homogéneo en $\varphi$ ⇒ $\mathbf A$ natural.
Núcleo de $K'$ = gradientes discretos ($\nabla\times\nabla=0$; además $g\perp\mathrm{im}\,G$). Gauges:
(a) árbol–coárbol: $a=0$ en las aristas de un árbol generador; el sistema reducido es SPD;
(b) CG sobre el sistema singular consistente desde $a_0=0$. $U$ es invariante de gauge.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from ..problems.problem import Problem3D
from ..solvers.base import EIGHT_PI, Budget, LinearSystem
from ..solvers.cg import CG
from ..solvers.precond import jacobi
from .mesh3d import Mesh3D, Quad3D, _coo, physical_points
from .nedelec3d import EdgeSpace, nedelec_values


def _fields(problem: Problem3D, mesh: Mesh3D, q: Quad3D):
    X, Y, Z = physical_points(mesh, q)
    return np.stack(problem.charge.particular_flux(X, Y, Z), -1), problem.dielectric(X, Y, Z)


def dual_operator(problem: Problem3D, mesh: Mesh3D, q: Quad3D) -> tuple[sp.csr_matrix, NDArray, float]:
    E = EdgeSpace(mesh)
    _, C = nedelec_values(q.s, q.t, q.u, mesh.h)                       # (P, 12, 3)
    Dp, eps = _fields(problem, mesh, q)                                # (ne, P, 3), (ne, P)
    w = q.w * mesh.h**3 / eps                                          # (ne, P)
    B = np.einsum("pai,pbi->pab", C, C).reshape(q.w.size, 144)
    K = _coo(E.conn, w @ B, E.n_edges)
    ge = np.einsum("ep,epi,pai->ea", w, Dp, C)
    g = np.bincount(E.conn.ravel(), weights=ge.ravel(), minlength=E.n_edges)
    c0 = float(np.sum(w * np.sum(Dp * Dp, -1)))
    return K, g, c0


def tree_cotree_system(problem: Problem3D, mesh: Mesh3D, q: Quad3D) -> LinearSystem:
    K, g, c0 = dual_operator(problem, mesh, q)
    E = EdgeSpace(mesh)
    free = np.setdiff1d(np.arange(E.n_edges), E.comb_tree())
    P = sp.csr_matrix((np.ones(free.size), (free, np.arange(free.size))), shape=(E.n_edges, free.size))
    return LinearSystem(K[free][:, free].tocsr(), -g[free], P, np.zeros(E.n_edges), "dual", c0 / EIGHT_PI, -1)


def singular_system(problem: Problem3D, mesh: Mesh3D, q: Quad3D) -> LinearSystem:
    K, g, c0 = dual_operator(problem, mesh, q)
    n = K.shape[0]
    return LinearSystem(K, -g, sp.identity(n, format="csr"), np.zeros(n), "dual", c0 / EIGHT_PI, -1)


def solve_dual_3d(problem: Problem3D, mesh: Mesh3D, q: Quad3D, gauge: str = "tree", rtol: float = 1e-12) -> NDArray:
    s = tree_cotree_system(problem, mesh, q) if gauge == "tree" else singular_system(problem, mesh, q)
    pre = jacobi(s.K) if gauge == "tree" else None
    tr = CG(pre).solve(s, np.zeros(s.n), Budget(max_iters=50_000, rtol=rtol, record_every=10**9))
    return s.expand(tr.final)


def upper_value_3d(problem: Problem3D, mesh: Mesh3D, q: Quad3D, a: NDArray) -> tuple[float, float]:
    r"""$U=\int|\mathbf D_p+\nabla\times\mathbf A_h|^2/8\pi\varepsilon$ y $\sum|$términos$|$."""
    E = EdgeSpace(mesh)
    _, C = nedelec_values(q.s, q.t, q.u, mesh.h)
    Dp, eps = _fields(problem, mesh, q)
    D = Dp + np.einsum("ea,pai->epi", a[E.conn], C)
    t = q.w * mesh.h**3 * np.sum(D * D, -1) / (EIGHT_PI * eps)
    return float(t.sum()), float(np.abs(t).sum())


def gap_value_3d(problem: Problem3D, mesh: Mesh3D, q: Quad3D, phi: NDArray, a: NDArray) -> float:
    from .mesh3d import shape_q1_3d
    E = EdgeSpace(mesh)
    _, C = nedelec_values(q.s, q.t, q.u, mesh.h)
    _, G = shape_q1_3d(q.s, q.t, q.u)
    Dp, eps = _fields(problem, mesh, q)
    D = Dp + np.einsum("ea,pai->epi", a[E.conn], C)
    grad = np.einsum("ea,pai->epi", phi[mesh.conn], G) / mesh.h
    R = D + eps[..., None] * grad
    return float(np.sum(q.w * mesh.h**3 * np.sum(R * R, -1) / (EIGHT_PI * eps)))


def cell_flux_defect(problem: Problem3D, mesh: Mesh3D, a: NDArray, order: int = 8) -> NDArray:
    r"""$|\oint_{\partial K}\mathbf D_h\cdot\mathbf n-4\pi\int_K\rho|$ por celda (caras con Gauss de `order`)."""
    from ..quadrature.gauss import gauss_legendre_01
    from .mesh3d import quad3d
    E = EdgeSpace(mesh)
    r = gauss_legendre_01(order)
    A2, B2 = np.meshgrid(r.t, r.t, indexing="ij")
    A2, B2, W2 = A2.ravel(), B2.ravel(), np.outer(r.w, r.w).ravel()
    flux = np.zeros(mesh.n_elems)
    i, j, k = mesh.ijk
    h = mesh.h
    for axis in range(3):
        for side, sgn in ((0.0, -1.0), (1.0, 1.0)):
            ref = [None, None, None]
            ref[axis] = np.full_like(A2, side)
            others = [d for d in range(3) if d != axis]
            ref[others[0]], ref[others[1]] = A2, B2
            s, t, u = ref
            _, C = nedelec_values(s, t, u, h)
            X, Y, Z = (i[:, None] + s) * h, (j[:, None] + t) * h, (k[:, None] + u) * h
            Dp = problem.charge.particular_flux(X, Y, Z)[axis]
            curl_n = np.einsum("ea,pa->ep", a[E.conn], C[:, :, axis])
            flux += sgn * np.sum((Dp + curl_n) * W2 * h**2, axis=1)
    q = quad3d(order)
    X, Y, Z = physical_points(mesh, q)
    charge = np.sum(problem.charge.density(X, Y, Z) * q.w * h**3, axis=1)
    return np.abs(flux - 4 * np.pi * charge)


@dataclass(frozen=True)
class Bounds3D:
    L: float
    U: float
    dq_L: float
    dq_U: float

    @property
    def gap(self) -> float:
        return self.U - self.L

    def contains(self, v: float) -> bool:
        return self.L - self.dq_L <= v <= self.U + self.dq_U
