r"""Cuadratura por elemento sobre la malla uniforme $n\times n$ de $[0,1]^2$ (Sec. 2.5).

Representación: una `Quadrature2D` es una tupla de bloques; cada bloque lleva índices de elemento
`elem` (m,), coordenadas de referencia `s, t` y pesos de referencia `w` con forma (1, P) (regla
tensorial compartida por todos los elementos del bloque) o (m, P) (subceldas propias de cada fila).
Peso físico = w * h^2; punto físico = ((i + s) h, (j + t) h) con e = i n + j.

`build_quadrature(n, order, interface, level)` construye SIEMPRE arrays nuevos (no comparte memoria
con otra instancia), de modo que la cuadratura de certificación es un objeto independiente de la de
resolución (exigencia del plan).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from .cutcell import Interface, subcells


@dataclass(frozen=True)
class Rule1D:
    t: NDArray[np.float64]  # nodos en [0, 1]
    w: NDArray[np.float64]  # pesos, suman 1


@lru_cache(maxsize=None)
def _leggauss(order: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    t, w = np.polynomial.legendre.leggauss(order)
    return tuple(0.5 * (t + 1.0)), tuple(0.5 * w)


def gauss_legendre_01(order: int) -> Rule1D:
    """Gauss–Legendre de `order` puntos en [0,1]: exacta para polinomios de grado 2 order - 1."""
    t, w = _leggauss(order)
    return Rule1D(np.array(t), np.array(w))


def tensor_rule(order: int) -> tuple[NDArray, NDArray, NDArray]:
    r = gauss_legendre_01(order)
    S, T = np.meshgrid(r.t, r.t, indexing="ij")
    return S.ravel(), T.ravel(), np.outer(r.w, r.w).ravel()


@dataclass(frozen=True)
class QuadBlock:
    elem: NDArray[np.int64]  # (m,)
    s: NDArray[np.float64]   # (1|m, P)
    t: NDArray[np.float64]
    w: NDArray[np.float64]

    @property
    def n_points(self) -> int:
        return int(self.elem.size * self.s.shape[1])


@dataclass(frozen=True)
class Quadrature2D:
    n: int
    order: int
    level: int
    blocks: tuple[QuadBlock, ...]

    @property
    def h(self) -> float:
        return 1.0 / self.n

    def points(self, b: QuadBlock) -> tuple[NDArray, NDArray]:
        """Coordenadas físicas (m, P) del bloque."""
        i, j = np.divmod(b.elem, self.n)
        return (i[:, None] + b.s) * self.h, (j[:, None] + b.t) * self.h

    def weights(self, b: QuadBlock) -> NDArray:
        """Pesos físicos (1|m, P)."""
        return b.w * self.h**2


def build_quadrature(n: int, order: int, interface: Interface | None = None, level: int = 6,
                     sub_order: int = 4) -> Quadrature2D:
    """Cuadratura por elemento. Celdas cortadas por `interface`: recta -> partición exacta con la
    misma regla de `order`; curva -> subdivisión recursiva hasta `level` con Gauss de `sub_order`."""
    S, T, Wt = tensor_rule(order)
    ne = n * n
    if interface is None:
        return Quadrature2D(n, order, level, (QuadBlock(np.arange(ne), S[None].copy(), T[None].copy(), Wt[None].copy()),))
    h = 1.0 / n
    e = np.arange(ne)
    i, j = np.divmod(e, n)
    cut = interface.cuts(i * h, (i + 1) * h, j * h, (j + 1) * h)
    blocks = [QuadBlock(e[~cut], S[None].copy(), T[None].copy(), Wt[None].copy())]
    if cut.any():
        el, s0, t0, ds, dt = subcells(interface, n, e[cut], level)
        q = order if interface.is_straight else sub_order
        Sq, Tq, Wq = tensor_rule(q)
        blocks.append(QuadBlock(el, s0[:, None] + ds[:, None] * Sq[None], t0[:, None] + dt[:, None] * Tq[None],
                                (ds * dt)[:, None] * Wq[None]))
    return Quadrature2D(n, order, level, tuple(blocks))


def integrate(q: Quadrature2D, f) -> float:
    r"""$\int_\Omega f$ con f(x, y) vectorizada."""
    total = 0.0
    for b in q.blocks:
        X, Y = q.points(b)
        total += float(np.sum(q.weights(b) * f(X, Y)))
    return total
