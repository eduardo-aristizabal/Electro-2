r"""Flujos equilibrados $RT_{[0]}$ en cuadrados (C10, Sec. 2.8), 2D, Dirichlet homogéneo, $f=4\pi\rho$.

En la celda $K$ (coordenadas de referencia $s,t$), con flujos $F$ por arista en orientación global
($+x$ en aristas verticales, $+y$ en horizontales):
$\boldsymbol\sigma=\big(F_L(1-s)+F_Rs,\ F_B(1-t)+F_Tt\big)/h$, $\int_K\nabla\cdot\boldsymbol\sigma=F_R-F_L+F_T-F_B$.

(a) Global: $\min\int|\boldsymbol\sigma|^2/\varepsilon$ s.a. $\int_K\nabla\cdot\boldsymbol\sigma=\int_Kf$ (punto de silla, directo).
(b) Local (Braess–Schöberl / Ern–Vohralík, orden más bajo): por vértice $a$,
$\min\|\varepsilon^{-1/2}(\boldsymbol\sigma_a+N_a\varepsilon\nabla\varphi_h)\|^2_{\omega_a}$ s.a.
$\int_K\nabla\cdot\boldsymbol\sigma_a=\int_K(N_af-\varepsilon\nabla N_a\cdot\nabla\varphi_h)$ y $\boldsymbol\sigma_a\cdot\mathbf n=0$ en $\partial\omega_a$
(vértices interiores) o en $\partial\omega_a\setminus\partial\Omega$ (vértices de frontera); $\boldsymbol\sigma_h=\sum_a\boldsymbol\sigma_a$.
Compatibilidad de los parches interiores = ortogonalidad de Galerkin: las cargas de parche se integran
con la MISMA cuadratura con la que se resolvió $\varphi_h$.

Cota (Prager–Synge con oscilación; Payne–Weinberger $\sqrt2h/\pi$):
$W-L\le(\eta_F+\eta_{\rm osc})^2/8\pi$, $U_{\rm eq}=L+(\eta_F+\eta_{\rm osc})^2/8\pi$.
$\min_K\varepsilon$ se toma sobre los puntos de la cuadratura de certificación (aproximación declarada).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numpy.typing import NDArray

from ..problems.problem import Problem
from ..quadrature.gauss import Quadrature2D
from ..solvers.base import EIGHT_PI
from .assemble2d import eval_q1, shape_q1
from .mesh2d import Mesh2D

FOUR_PI = 4 * np.pi
SIGN = np.array([-1.0, 1.0, -1.0, 1.0])  # signos de L, R, B, T en la divergencia


def n_edges(n: int) -> int:
    return 2 * n * (n + 1)


def vedge(n: int, i, j):
    """Arista vertical x = i h, y en [j h, (j+1) h]."""
    return np.asarray(i) * n + j


def hedge(n: int, i, j):
    """Arista horizontal y = j h, x en [i h, (i+1) h]."""
    return n * (n + 1) + np.asarray(i) * (n + 1) + j


def cell_edges(n: int) -> NDArray:
    """(n*n, 4): L, R, B, T de cada celda e = i n + j."""
    i, j = np.divmod(np.arange(n * n), n)
    return np.stack([vedge(n, i, j), vedge(n, i + 1, j), hedge(n, i, j), hedge(n, i, j + 1)], -1)


def rt_ref(s: NDArray, t: NDArray) -> NDArray:
    """Funciones de referencia (..., 4, 2): L=((1-s),0), R=(s,0), B=(0,1-t), T=(0,t)."""
    z = np.zeros_like(s)
    return np.stack([np.stack([1 - s, z], -1), np.stack([s, z], -1), np.stack([z, 1 - t], -1), np.stack([z, t], -1)], -2)


def _cell_tensor(quad: Quadrature2D) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """Bloque único (sin celdas cortadas): elementos, X, Y, pesos de referencia y psi (P,4,2)."""
    assert len(quad.blocks) == 1 and quad.blocks[0].s.shape[0] == 1, "solo eps suave (sin celdas cortadas)"
    b = quad.blocks[0]
    X, Y = quad.points(b)
    return b, X, Y, rt_ref(b.s[0], b.t[0])


def sigma_at(mesh: Mesh2D, quad: Quadrature2D, F: NDArray) -> NDArray:
    r"""$\boldsymbol\sigma_h$ en los puntos (ne, P, 2)."""
    b, _, _, psi = _cell_tensor(quad)
    return np.einsum("ea,pai->epi", F[cell_edges(mesh.n)[b.elem]], psi) / mesh.h


def global_flux(problem: Problem, mesh: Mesh2D, quad: Quadrature2D) -> NDArray:
    n = mesh.n
    b, X, Y, psi = _cell_tensor(quad)
    w = b.w[0]
    inv = 1.0 / problem.dielectric(X, Y)
    Me = np.einsum("ep,p,pai,pbi->eab", inv, w, psi, psi)              # (ne, 4, 4), sin escala
    ce = cell_edges(n)
    rows = np.repeat(ce, 4, axis=1).ravel()
    cols = np.tile(ce, (1, 4)).ravel()
    M = sp.coo_matrix((Me.ravel(), (rows, cols)), shape=(n_edges(n),) * 2).tocsr()
    B = sp.coo_matrix((np.tile(SIGN, n * n), (np.repeat(np.arange(n * n), 4), ce.ravel())), shape=(n * n, n_edges(n))).tocsr()
    fK = np.sum(FOUR_PI * problem.charge.density(X, Y) * quad.weights(b), axis=1)
    KKT = sp.bmat([[M, B.T], [B, None]]).tocsc()
    sol = spla.spsolve(KKT, np.r_[np.zeros(n_edges(n)), fK])
    return sol[: n_edges(n)]


# --------------------------------------------------------------------------------- local (parches)
# Ranuras del parche del vértice (i, j): 0 W, 1 E, 2 S, 3 N (aristas que salen de a),
# 4 SW-izq, 5 SW-inf, 6 SE-der, 7 SE-inf, 8 NW-izq, 9 NW-sup, 10 NE-der, 11 NE-sup.
# Celdas: 0 SW (i-1, j-1), 1 SE (i, j-1), 2 NW (i-1, j), 3 NE (i, j); para cada una: ranura de L, R, B, T
# y nodo local Q1 que es el vértice a.
CELL_OFFSETS = ((-1, -1), (0, -1), (-1, 0), (0, 0))
CELL_SLOTS = np.array([[4, 2, 5, 0], [2, 6, 7, 1], [8, 3, 0, 9], [3, 10, 1, 11]])
CELL_VERTEX_LOCAL = np.array([2, 3, 1, 0])


def _patch_slots(n: int) -> tuple[NDArray, NDArray]:
    """Aristas globales (V, 12) (-1 si no permitida) y celdas (V, 4) (-1 si no existe)."""
    I, J = np.divmod(np.arange((n + 1) ** 2), n + 1)
    on_bd = (I == 0) | (I == n) | (J == 0) | (J == n)
    cells = np.full((I.size, 4), -1)
    for c, (di, dj) in enumerate(CELL_OFFSETS):
        ci, cj = I + di, J + dj
        ok = (ci >= 0) & (ci < n) & (cj >= 0) & (cj < n)
        cells[ok, c] = (ci * n + cj)[ok]
    edges = np.full((I.size, 12), -1)
    for c in range(4):
        ok = cells[:, c] >= 0
        ce = cell_edges(n)[cells[ok, c]]                                   # (m, 4)
        for loc in range(4):
            slot = CELL_SLOTS[c, loc]
            g = ce[:, loc]
            if slot >= 4:  # arista exterior del parche: solo si está en dOmega y a es de frontera
                if loc < 2:
                    on = np.isin(g // n, (0, n))
                else:
                    on = np.isin((g - n * (n + 1)) % (n + 1), (0, n))
                tgt = np.where(on & on_bd[ok], g, -1)
            else:
                tgt = g
            col = edges[ok, slot]
            edges[ok, slot] = np.where(col >= 0, col, tgt)
    return edges, cells


def local_flux(problem: Problem, mesh: Mesh2D, quad_solve: Quadrature2D, phi: NDArray) -> NDArray:
    n, h = mesh.n, mesh.h
    b, X, Y, psi = _cell_tensor(quad_solve)
    w = b.w[0]
    eps = problem.dielectric(X, Y)
    f = FOUR_PI * problem.charge.density(X, Y)
    N, Ns, Nt = shape_q1(b.s[0], b.t[0])                                # (P, 4)
    _, gx, gy = eval_q1(mesh, quad_solve, b, phi)                       # (ne, P)
    Me = np.einsum("ep,p,pai,pbi->eab", 1.0 / eps, w, psi, psi)         # (ne, 4, 4)
    Ce = h * np.einsum("p,pv,pai,epi->eva", w, N, psi, np.stack([gx, gy], -1))   # (ne, 4 vért., 4 aristas)
    gradN = np.stack([Ns, Nt], -1) / h                                  # (P, 4, 2)
    Re = h**2 * np.einsum("p,ep,pv->ev", w, f, N) - h**2 * np.einsum("p,ep,pvi,epi->ev", w, eps, gradN, np.stack([gx, gy], -1))
    edges, cells = _patch_slots(n)
    V = edges.shape[0]
    M = np.zeros((V, 12, 12))
    c = np.zeros((V, 12))
    B = np.zeros((V, 4, 12))
    r = np.zeros((V, 4))
    for k in range(4):
        ok = cells[:, k] >= 0
        e = cells[ok, k]
        sl = CELL_SLOTS[k]
        M[np.ix_(ok, sl, sl)] += Me[e]
        c[np.ix_(ok, sl)] += Ce[e, CELL_VERTEX_LOCAL[k]]
        B[np.flatnonzero(ok)[:, None], k, sl[None, :]] = SIGN
        r[ok, k] = Re[e, CELL_VERTEX_LOCAL[k]]
    bad = edges < 0
    M[bad] = 0.0
    M.transpose(0, 2, 1)[bad] = 0.0
    M[np.arange(V)[:, None], np.arange(12), np.arange(12)] += bad.astype(float)
    c[bad] = 0.0
    B.transpose(0, 2, 1)[bad] = 0.0
    KKT = np.zeros((V, 16, 16))
    KKT[:, :12, :12] = M
    KKT[:, :12, 12:] = B.transpose(0, 2, 1)
    KKT[:, 12:, :12] = B
    rhs = np.concatenate([-c, r], -1)
    sol = np.einsum("vij,vj->vi", np.linalg.pinv(KKT, rcond=1e-13), rhs)[:, :12]
    F = np.zeros(n_edges(n))
    np.add.at(F, edges[~bad], sol[~bad])
    return F


@dataclass(frozen=True)
class EqEstimate:
    L: float
    eta_F: float
    eta_osc: float
    div_residual: float      # max_K |mean div sigma - Pi_0 f|

    @property
    def U_eq(self) -> float:
        return self.L + (self.eta_F + self.eta_osc) ** 2 / EIGHT_PI


def estimate(problem: Problem, mesh: Mesh2D, quad: Quadrature2D, phi: NDArray, F: NDArray, L: float) -> EqEstimate:
    n, h = mesh.n, mesh.h
    b, X, Y, _ = _cell_tensor(quad)
    W = quad.weights(b)
    eps = problem.dielectric(X, Y)
    f = FOUR_PI * problem.charge.density(X, Y)
    _, gx, gy = eval_q1(mesh, quad, b, phi)
    S = sigma_at(mesh, quad, F)
    eta_F = float(np.sqrt(np.sum(W * ((S[..., 0] + eps * gx) ** 2 + (S[..., 1] + eps * gy) ** 2) / eps)))
    fbar = np.sum(W * f, axis=1) / h**2
    osc2 = np.sum(W * (f - fbar[:, None]) ** 2, axis=1)
    eta_osc = float(np.sqrt(np.sum((np.sqrt(2) * h / np.pi) ** 2 * osc2 / eps.min(axis=1))))
    div = (F[cell_edges(n)] @ SIGN) / h**2
    return EqEstimate(L, eta_F, eta_osc, float(np.max(np.abs(div[b.elem] - fbar))))
