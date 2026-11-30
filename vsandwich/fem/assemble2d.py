r"""Ensamblado Q1 vectorizado (einsum/matmul + COO), sin bucles por elemento.

Un único ensamblador de rigidez $K^{(c)}_{ab}=\int_\Omega c\,\nabla N_a\cdot\nabla N_b$ parametrizado por el
coeficiente $c$ ($\varepsilon$ para el primal, $1/\varepsilon$ para el dual), más
$M_{ab}=\int N_aN_b$, $\int fN_a$ y $\int\mathbf v\cdot\mathrm{rot}\,N_a=\int(v_x\partial_yN_a-v_y\partial_xN_a)$.
Formas: un bloque de cuadratura tiene `m` elementos y `P` puntos; las funciones de forma tienen
forma (1|m, P, 4); las matrices locales (m, 16).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from ..quadrature.gauss import QuadBlock, Quadrature2D
from .mesh2d import Mesh2D

Coef = Callable[[NDArray, NDArray], NDArray]


def shape_q1(s: NDArray, t: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    r"""$N_a$, $\partial_sN_a$, $\partial_tN_a$ en el cuadrado de referencia; formas (..., 4)."""
    N = np.stack([(1 - s) * (1 - t), s * (1 - t), s * t, (1 - s) * t], -1)
    Ns = np.stack([-(1 - t), 1 - t, t, -t], -1)
    Nt = np.stack([-(1 - s), -s, s, 1 - s], -1)
    return N, Ns, Nt


def _contract(a: NDArray, B: NDArray) -> NDArray:
    r"""$\sum_p a_{mp}B_{mpk}$ con B de forma (1|m, P, K)."""
    return a @ B[0] if B.shape[0] == 1 else np.einsum("mp,mpk->mk", a, B)


def _coo(mesh: Mesh2D, elem: NDArray, Ke: NDArray) -> sp.coo_matrix:
    c = mesh.conn[elem]
    rows = np.repeat(c, 4, axis=1).ravel()
    cols = np.tile(c, (1, 4)).ravel()
    return sp.coo_matrix((Ke.ravel(), (rows, cols)), shape=(mesh.n_nodes, mesh.n_nodes))


def stiffness(mesh: Mesh2D, quad: Quadrature2D, coef: Coef) -> sp.csr_matrix:
    r"""$K_{ab}=\int c\,\nabla N_a\cdot\nabla N_b$ (simétrica)."""
    assert quad.n == mesh.n
    K = sp.csr_matrix((mesh.n_nodes, mesh.n_nodes))
    for b in quad.blocks:
        X, Y = quad.points(b)
        cw = coef(X, Y) * quad.weights(b)
        _, Ns, Nt = shape_q1(b.s, b.t)
        B = (Ns[..., :, None] * Ns[..., None, :] + Nt[..., :, None] * Nt[..., None, :]).reshape(*Ns.shape[:2], 16)
        K = K + _coo(mesh, b.elem, _contract(cw, B) / mesh.h**2).tocsr()
    return K


def mass(mesh: Mesh2D, quad: Quadrature2D) -> sp.csr_matrix:
    M = sp.csr_matrix((mesh.n_nodes, mesh.n_nodes))
    for b in quad.blocks:
        N, _, _ = shape_q1(b.s, b.t)
        B = (N[..., :, None] * N[..., None, :]).reshape(*N.shape[:2], 16)
        w = np.broadcast_to(quad.weights(b), (b.elem.size, b.s.shape[1]))
        M = M + _coo(mesh, b.elem, _contract(w, B)).tocsr()
    return M


def _scatter(mesh: Mesh2D, elem: NDArray, ve: NDArray) -> NDArray:
    return np.bincount(mesh.conn[elem].ravel(), weights=ve.ravel(), minlength=mesh.n_nodes)


def load(mesh: Mesh2D, quad: Quadrature2D, f: Coef) -> NDArray:
    r"""$b_a=\int fN_a$."""
    out = np.zeros(mesh.n_nodes)
    for b in quad.blocks:
        X, Y = quad.points(b)
        N, _, _ = shape_q1(b.s, b.t)
        out += _scatter(mesh, b.elem, _contract(f(X, Y) * quad.weights(b), N))
    return out


def load_rot(mesh: Mesh2D, quad: Quadrature2D, v: Callable[[NDArray, NDArray], tuple[NDArray, NDArray]]) -> NDArray:
    r"""$\int\mathbf v\cdot\mathrm{rot}\,N_a=\int(v_x\partial_yN_a-v_y\partial_xN_a)$, $\mathrm{rot}\,\psi=(\partial_y\psi,-\partial_x\psi)$."""
    out = np.zeros(mesh.n_nodes)
    for b in quad.blocks:
        X, Y = quad.points(b)
        vx, vy = v(X, Y)
        w = quad.weights(b)
        _, Ns, Nt = shape_q1(b.s, b.t)
        out += _scatter(mesh, b.elem, (_contract(vx * w, Nt) - _contract(vy * w, Ns)) / mesh.h)
    return out


def eval_q1(mesh: Mesh2D, quad: Quadrature2D, b: QuadBlock, u: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    r"""Valor y gradiente físico de $u_h=\sum_au_aN_a$ en los puntos del bloque; formas (m, P)."""
    ue = u[mesh.conn[b.elem]]
    N, Ns, Nt = shape_q1(b.s, b.t)
    if N.shape[0] == 1:
        return ue @ N[0].T, ue @ Ns[0].T / mesh.h, ue @ Nt[0].T / mesh.h
    return (np.einsum("ma,mpa->mp", ue, N), np.einsum("ma,mpa->mp", ue, Ns) / mesh.h,
            np.einsum("ma,mpa->mp", ue, Nt) / mesh.h)


def eval_at(mesh: Mesh2D, u: NDArray, x: NDArray, y: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    r"""$u_h$, $\partial_xu_h$, $\partial_yu_h$ en puntos arbitrarios (en una arista se usa el elemento inferior/izquierdo)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    i = np.clip(np.floor(x / mesh.h).astype(int), 0, mesh.n - 1)
    j = np.clip(np.floor(y / mesh.h).astype(int), 0, mesh.n - 1)
    s, t = x / mesh.h - i, y / mesh.h - j
    N, Ns, Nt = shape_q1(s, t)
    ue = u[mesh.conn[i * mesh.n + j]]
    return np.sum(ue * N, -1), np.sum(ue * Ns, -1) / mesh.h, np.sum(ue * Nt, -1) / mesh.h
