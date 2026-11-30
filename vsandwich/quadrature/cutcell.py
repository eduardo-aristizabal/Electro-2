r"""Celdas cortadas por una interfaz de $\varepsilon$ discontinua (Sec. 2.5 (ii)–(iii)).

`HorizontalLine(a)`: la celda $[x_0,x_1]\times[y_0,y_1]$ con $y_0<a<y_1$ se parte EXACTAMENTE en dos
rectángulos (la integral por elemento es exacta con la regla tensorial).
`Circle`: subdivisión recursiva vectorizada en cuadrantes; en cada nivel solo se subdividen las
subceldas que siguen cortadas; tras `level` niveles todas se cierran.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray


@runtime_checkable
class Interface(Protocol):
    is_straight: bool

    def cuts(self, x0: NDArray, x1: NDArray, y0: NDArray, y1: NDArray) -> NDArray[np.bool_]: ...


@dataclass(frozen=True)
class HorizontalLine:
    a: float
    is_straight: bool = True

    def cuts(self, x0: NDArray, x1: NDArray, y0: NDArray, y1: NDArray) -> NDArray[np.bool_]:
        return (y0 < self.a) & (self.a < y1)


@dataclass(frozen=True)
class Circle:
    xc: float
    yc: float
    r: float
    is_straight: bool = False

    def cuts(self, x0: NDArray, x1: NDArray, y0: NDArray, y1: NDArray) -> NDArray[np.bool_]:
        dx = np.maximum(np.maximum(x0 - self.xc, 0.0), self.xc - x1)
        dy = np.maximum(np.maximum(y0 - self.yc, 0.0), self.yc - y1)
        dmin2 = dx**2 + dy**2
        fx = np.maximum(np.abs(x0 - self.xc), np.abs(x1 - self.xc))
        fy = np.maximum(np.abs(y0 - self.yc), np.abs(y1 - self.yc))
        dmax2 = fx**2 + fy**2
        return (dmin2 < self.r**2) & (self.r**2 < dmax2)


@dataclass(frozen=True)
class Circles:
    r"""Unión de círculos del mismo radio (arreglos de discos): una celda está cortada si la corta alguno."""

    centers: tuple[tuple[float, float], ...]
    r: float
    is_straight: bool = False

    def cuts(self, x0: NDArray, x1: NDArray, y0: NDArray, y1: NDArray) -> NDArray[np.bool_]:
        out = np.zeros(np.broadcast(x0, y0).shape, dtype=bool)
        for xc, yc in self.centers:
            out |= Circle(xc, yc, self.r).cuts(x0, x1, y0, y1)
        return out


def subcells(interface: Interface, n: int, elems: NDArray, level: int
             ) -> tuple[NDArray, NDArray, NDArray, NDArray, NDArray]:
    """Subrectángulos (elem, s0, t0, ds, dt) en coordenadas de referencia de las celdas `elems`."""
    h = 1.0 / n
    i, j = np.divmod(elems, n)
    if isinstance(interface, HorizontalLine):
        tau = (interface.a - j * h) / h
        el = np.concatenate([elems, elems])
        zeros, ones = np.zeros_like(tau), np.ones_like(tau)
        return el, np.concatenate([zeros, zeros]), np.concatenate([zeros, tau]), np.concatenate([ones, ones]), \
            np.concatenate([tau, 1 - tau])
    done: list[tuple[NDArray, ...]] = []
    el, s0, t0, size = elems.copy(), np.zeros(elems.size), np.zeros(elems.size), np.ones(elems.size)
    for _ in range(level):
        half = 0.5 * size
        el = np.repeat(el, 4)
        s0 = np.repeat(s0, 4) + np.tile([0.0, 1.0, 0.0, 1.0], s0.size) * np.repeat(half, 4)
        t0 = np.repeat(t0, 4) + np.tile([0.0, 0.0, 1.0, 1.0], t0.size) * np.repeat(half, 4)
        size = np.repeat(half, 4)
        ii, jj = np.divmod(el, n)
        x0, y0 = (ii + s0) * h, (jj + t0) * h
        c = interface.cuts(x0, x0 + size * h, y0, y0 + size * h)
        done.append((el[~c], s0[~c], t0[~c], size[~c]))
        el, s0, t0, size = el[c], s0[c], t0[c], size[c]
    done.append((el, s0, t0, size))
    E, S0, T0, SZ = (np.concatenate(a) for a in zip(*done))
    return E, S0, T0, SZ, SZ.copy()
