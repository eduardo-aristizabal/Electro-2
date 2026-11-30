r"""Malla uniforme de $n^3$ cubos en $[0,1]^3$, Q1 trilineal y primal 3D (Sec. 2.7, misma forma que 2.2).

Nodo $(i,j,k)\mapsto(i(n+1)+j)(n+1)+k$; elemento $e=(i\,n+j)\,n+k$; vértice local $l=d_s+2d_t+4d_u$.
Cuadratura tensorial por elemento (solo $\varepsilon$ suave en 3D). Dirichlet homogéneo.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from ..problems.problem import Problem3D
from ..quadrature.gauss import gauss_legendre_01
from ..solvers.base import EIGHT_PI, LinearSystem

FOUR_PI = 4 * np.pi
LOCAL = np.array([(l & 1, (l >> 1) & 1, (l >> 2) & 1) for l in range(8)])  # (8, 3) offsets (ds, dt, du)


@dataclass(frozen=True)
class Mesh3D:
    n: int

    @property
    def h(self) -> float:
        return 1.0 / self.n

    @property
    def n_nodes(self) -> int:
        return (self.n + 1) ** 3

    @property
    def n_elems(self) -> int:
        return self.n**3

    def node(self, i: NDArray, j: NDArray, k: NDArray) -> NDArray:
        return (np.asarray(i) * (self.n + 1) + j) * (self.n + 1) + k

    @cached_property
    def ijk(self) -> tuple[NDArray, NDArray, NDArray]:
        e = np.arange(self.n_elems)
        ij, k = np.divmod(e, self.n)
        i, j = np.divmod(ij, self.n)
        return i, j, k

    @cached_property
    def conn(self) -> NDArray:
        i, j, k = self.ijk
        return np.stack([self.node(i + a, j + b, k + c) for a, b, c in LOCAL], -1)

    @cached_property
    def interior(self) -> NDArray[np.bool_]:
        m = np.arange(self.n_nodes)
        ij, k = np.divmod(m, self.n + 1)
        i, j = np.divmod(ij, self.n + 1)
        return (i > 0) & (i < self.n) & (j > 0) & (j < self.n) & (k > 0) & (k < self.n)


@dataclass(frozen=True)
class Quad3D:
    """Regla tensorial de referencia (P,) y puntos físicos (n_e, P)."""

    order: int
    s: NDArray
    t: NDArray
    u: NDArray
    w: NDArray


def quad3d(order: int) -> Quad3D:
    r = gauss_legendre_01(order)
    S, T, U = np.meshgrid(r.t, r.t, r.t, indexing="ij")
    W = np.einsum("i,j,k->ijk", r.w, r.w, r.w)
    return Quad3D(order, S.ravel(), T.ravel(), U.ravel(), W.ravel())


def physical_points(mesh: Mesh3D, q: Quad3D) -> tuple[NDArray, NDArray, NDArray]:
    i, j, k = mesh.ijk
    h = mesh.h
    return (i[:, None] + q.s) * h, (j[:, None] + q.t) * h, (k[:, None] + q.u) * h


def shape_q1_3d(s: NDArray, t: NDArray, u: NDArray) -> tuple[NDArray, NDArray]:
    """Valores (P, 8) y gradientes de referencia (P, 8, 3)."""
    f = [np.stack([1 - v, v], -1) for v in (s, t, u)]                 # (P, 2)
    df = np.array([-1.0, 1.0])
    a, b, c = LOCAL[:, 0], LOCAL[:, 1], LOCAL[:, 2]
    N = f[0][:, a] * f[1][:, b] * f[2][:, c]
    G = np.stack([df[a] * f[1][:, b] * f[2][:, c], f[0][:, a] * df[b] * f[2][:, c], f[0][:, a] * f[1][:, b] * df[c]], -1)
    return N, G


def _coo(rows_e: NDArray, Ke: NDArray, size: int) -> sp.csr_matrix:
    m = rows_e.shape[1]
    r = np.repeat(rows_e, m, axis=1).ravel()
    c = np.tile(rows_e, (1, m)).ravel()
    return sp.coo_matrix((Ke.ravel(), (r, c)), shape=(size, size)).tocsr()


def primal_system_3d(problem: Problem3D, mesh: Mesh3D, q: Quad3D) -> LinearSystem:
    X, Y, Z = physical_points(mesh, q)
    N, G = shape_q1_3d(q.s, q.t, q.u)
    cw = problem.dielectric(X, Y, Z) * q.w * mesh.h                   # eps w h^3 / h^2
    B = np.einsum("pai,pbi->pab", G, G).reshape(q.w.size, 64)
    K = _coo(mesh.conn, cw @ B, mesh.n_nodes)
    b = np.bincount(mesh.conn.ravel(), weights=((problem.charge.density(X, Y, Z) * q.w * mesh.h**3) @ N).ravel(),
                    minlength=mesh.n_nodes)
    free = np.flatnonzero(mesh.interior)
    P = sp.csr_matrix((np.ones(free.size), (free, np.arange(free.size))), shape=(mesh.n_nodes, free.size))
    return LinearSystem(K[free][:, free].tocsr(), FOUR_PI * b[free], P, np.zeros(mesh.n_nodes), "primal", 0.0, +1)


def lower_value_3d(problem: Problem3D, mesh: Mesh3D, q: Quad3D, phi: NDArray) -> tuple[float, float]:
    r"""$L=\int[\rho\varphi-\varepsilon|\nabla\varphi|^2/8\pi]$ y $\sum|$términos$|$ (piso de redondeo)."""
    X, Y, Z = physical_points(mesh, q)
    N, G = shape_q1_3d(q.s, q.t, q.u)
    pe = phi[mesh.conn]                                                 # (ne, 8)
    v = pe @ N.T
    g = np.einsum("ea,pai->epi", pe, G) / mesh.h
    a = problem.charge.density(X, Y, Z) * v
    c = problem.dielectric(X, Y, Z) * np.sum(g * g, -1) / EIGHT_PI
    w = q.w * mesh.h**3
    return float(np.sum(w * (a - c))), float(np.sum(w * (np.abs(a) + c)))
