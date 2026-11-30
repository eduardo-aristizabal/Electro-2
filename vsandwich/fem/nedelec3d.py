r"""Elementos de arista de Nédélec de primera especie, orden más bajo, en hexaedros (Sec. 2.7).

Referencia $(s,t,u)\in[0,1]^3$. Aristas paralelas a $x$ en $(t,u)\in\{(0,0),(1,0),(0,1),(1,1)\}$:
$\mathbf N=\frac1h(1-t)(1-u)\hat x,\ \frac1ht(1-u)\hat x,\ \frac1h(1-t)u\,\hat x,\ \frac1htu\,\hat x$; las de $y$ y $z$ por
permutación cíclica $(x,y,z;s,t,u)\to(y,z,x;t,u,s)$. El dof es la circulación $\int_e\mathbf A\cdot\hat\tau$ (orientación $+$
del eje: sin signos en malla estructurada). Rotacionales (constantes en dos variables, lineales en una):
$\nabla\times[f(t,u)\hat x/h]=(0,\partial_uf,-\partial_tf)/h^2$, y cíclicos. $\nabla\times\mathbf N_a\in RT_{[0]}$ con
divergencia nula EXACTA. Número de aristas: $3n(n+1)^2$.

Numeración global: $x$: $(i\in[0,n),j,k\in[0,n])\mapsto(i(n+1)+j)(n+1)+k$; $y$: $n(n+1)^2+(i\,n+j)(n+1)+k$
con $j\in[0,n)$; $z$: $2n(n+1)^2+(i(n+1)+j)\,n+k$ con $k\in[0,n)$.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import NDArray

from .mesh3d import Mesh3D

PAIRS = ((0, 0), (1, 0), (0, 1), (1, 1))  # (primera, segunda) coordenada transversal


@dataclass(frozen=True)
class EdgeSpace:
    mesh: Mesh3D

    @property
    def n_edges(self) -> int:
        n = self.mesh.n
        return 3 * n * (n + 1) ** 2

    def ex(self, i, j, k):
        n = self.mesh.n
        return (np.asarray(i) * (n + 1) + j) * (n + 1) + k

    def ey(self, i, j, k):
        n = self.mesh.n
        return n * (n + 1) ** 2 + (np.asarray(i) * n + j) * (n + 1) + k

    def ez(self, i, j, k):
        n = self.mesh.n
        return 2 * n * (n + 1) ** 2 + (np.asarray(i) * (n + 1) + j) * n + k

    @cached_property
    def conn(self) -> NDArray:
        """(n_e, 12): x-aristas (t,u) en PAIRS, y-aristas (u,s), z-aristas (s,t)."""
        i, j, k = self.mesh.ijk
        cols = [self.ex(i, j + a, k + b) for a, b in PAIRS]
        cols += [self.ey(i + b, j, k + a) for a, b in PAIRS]
        cols += [self.ez(i + a, j + b, k) for a, b in PAIRS]
        return np.stack(cols, -1)

    @cached_property
    def endpoints(self) -> tuple[NDArray, NDArray]:
        """Nodos (inicio, fin) de cada arista en el sentido + del eje."""
        n, m = self.mesh.n, self.mesh.node
        I, J, K = np.meshgrid(np.arange(n), np.arange(n + 1), np.arange(n + 1), indexing="ij")
        a = [m(I, J, K).ravel()]
        b = [m(I + 1, J, K).ravel()]
        I, J, K = np.meshgrid(np.arange(n + 1), np.arange(n), np.arange(n + 1), indexing="ij")
        a.append(m(I, J, K).ravel())
        b.append(m(I, J + 1, K).ravel())
        I, J, K = np.meshgrid(np.arange(n + 1), np.arange(n + 1), np.arange(n), indexing="ij")
        a.append(m(I, J, K).ravel())
        b.append(m(I, J, K + 1).ravel())
        return np.concatenate(a), np.concatenate(b)

    def gradient_matrix(self):
        """Gradiente discreto G (aristas x nodos): (G v)_e = v(fin) - v(inicio). Núcleo del rotacional."""
        import scipy.sparse as sp
        a, b = self.endpoints
        r = np.arange(self.n_edges)
        return sp.csr_matrix((np.r_[-np.ones(r.size), np.ones(r.size)], (np.r_[r, r], np.r_[a, b])),
                             shape=(self.n_edges, self.mesh.n_nodes))

    def comb_tree(self) -> NDArray:
        """Árbol generador 'peine': x-aristas con j=k=0, y-aristas con k=0, todas las z-aristas."""
        n = self.mesh.n
        tx = self.ex(np.arange(n), 0, 0)
        I, J = np.meshgrid(np.arange(n + 1), np.arange(n), indexing="ij")
        ty = self.ey(I, J, 0).ravel()
        tz = np.arange(2 * n * (n + 1) ** 2, self.n_edges)
        return np.concatenate([tx, ty, tz])


def nedelec_values(s: NDArray, t: NDArray, u: NDArray, h: float) -> tuple[NDArray, NDArray]:
    r"""Valores (P, 12, 3) y rotacionales (P, 12, 3) físicos en puntos de referencia."""
    P = s.size
    dt = np.result_type(s, t, u, float)  # admite complejos (paso complejo en los tests)
    val = np.zeros((P, 12, 3), dtype=dt)
    cur = np.zeros((P, 12, 3), dtype=dt)
    lin = lambda v, a: v if a else 1 - v  # noqa: E731
    dlin = lambda a: 1.0 if a else -1.0   # noqa: E731
    for q, (a, b) in enumerate(PAIRS):
        # x-aristas: f(t,u)
        val[:, q, 0] = lin(t, a) * lin(u, b) / h
        cur[:, q, 1] = lin(t, a) * dlin(b) / h**2
        cur[:, q, 2] = -dlin(a) * lin(u, b) / h**2
        # y-aristas: g(u,s) (primera = u, segunda = s)
        val[:, 4 + q, 1] = lin(u, a) * lin(s, b) / h
        cur[:, 4 + q, 2] = lin(u, a) * dlin(b) / h**2
        cur[:, 4 + q, 0] = -dlin(a) * lin(s, b) / h**2
        # z-aristas: k(s,t) (primera = s, segunda = t)
        val[:, 8 + q, 2] = lin(s, a) * lin(t, b) / h
        cur[:, 8 + q, 0] = lin(s, a) * dlin(b) / h**2
        cur[:, 8 + q, 1] = -dlin(a) * lin(t, b) / h**2
    return val, cur
