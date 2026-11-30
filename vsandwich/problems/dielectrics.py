r"""Permitividades $\varepsilon(\mathbf r)>0$ (gaussianas, adimensionales).

Contrato (Sec. 3): `eps(x, y, xp)` vectorizado y `interface()` con la geometría de la
discontinuidad (o `None` si $\varepsilon$ es suave), que usa la cuadratura de celdas cortadas.
Las que intervienen en fuerzas exponen además `d_dx` = $\partial_x\varepsilon$ (Hellmann–Feynman).
"""
from __future__ import annotations

from dataclasses import dataclass
from types import ModuleType
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ..quadrature.cutcell import Circle, Circles, HorizontalLine, Interface

Arr = Any


@runtime_checkable
class Dielectric(Protocol):
    def __call__(self, x: Arr, y: Arr, xp: ModuleType = np) -> Arr: ...
    def interface(self) -> Interface | None: ...


@runtime_checkable
class Dielectric3D(Protocol):
    def __call__(self, x: Arr, y: Arr, z: Arr, xp: ModuleType = np) -> Arr: ...


def _step(u: Arr, w: float, xp: ModuleType) -> Arr:
    r"""$\tfrac12(1-\tanh(u/w))$: 1 para $u\ll0$, 0 para $u\gg0$."""
    return 0.5 * (1.0 - xp.tanh(u / w))


@dataclass(frozen=True)
class Uniform:
    value: float = 1.0

    def __call__(self, x: Arr, y: Arr, xp: ModuleType = np) -> Arr:
        return self.value + 0.0 * x * y

    def interface(self) -> Interface | None:
        return None


@dataclass(frozen=True)
class Scaled:
    r"""$\lambda\varepsilon$ (invariante de escala $W\to W/\lambda$)."""

    base: Dielectric
    lam: float

    def __call__(self, x: Arr, y: Arr, xp: ModuleType = np) -> Arr:
        return self.lam * self.base(x, y, xp)

    def interface(self) -> Interface | None:
        return self.base.interface()


@dataclass(frozen=True)
class SmoothDisk:
    r"""PB: $\varepsilon=1+(\varepsilon_{\max}-1)\tfrac12[1-\tanh((r-r_0)/w)]$."""

    eps_in: float = 5.0
    xc: float = 0.5
    yc: float = 0.5
    r0: float = 0.22
    w: float = 0.04

    def __call__(self, x: Arr, y: Arr, xp: ModuleType = np) -> Arr:
        r = xp.sqrt((x - self.xc) ** 2 + (y - self.yc) ** 2)
        return 1.0 + (self.eps_in - 1.0) * _step(r - self.r0, self.w, xp)

    def interface(self) -> Interface | None:
        return None


@dataclass(frozen=True)
class ProductSine:
    r"""$\varepsilon=1+\delta\sin2\pi x\,\{\cos|\sin\}2\pi y$ (S1b: $\delta=\tfrac12$, cos; C10: $\delta=0.2$, sin)."""

    delta: float
    cos_y: bool

    def __call__(self, x: Arr, y: Arr, xp: ModuleType = np) -> Arr:
        fy = xp.cos(2 * np.pi * y) if self.cos_y else xp.sin(2 * np.pi * y)
        return 1.0 + self.delta * xp.sin(2 * np.pi * x) * fy

    def interface(self) -> Interface | None:
        return None


@dataclass(frozen=True)
class TwoLayer:
    r"""S2: $\varepsilon_1$ para $y<a$, $\varepsilon_2$ para $y>a$ (interfaz recta horizontal)."""

    eps1: float
    eps2: float
    a: float

    def __call__(self, x: Arr, y: Arr, xp: ModuleType = np) -> Arr:
        return xp.where(y < self.a, self.eps1, self.eps2) + 0.0 * x

    def interface(self) -> Interface | None:
        return HorizontalLine(self.a)


@dataclass(frozen=True)
class SmoothSlab:
    r"""S3: losa $\varepsilon_s$ que ocupa $x<x_s$ (y $y_0<y<y_1$ si `y_range`), bordes tanh de ancho $w$.

    $\varepsilon=1+(\varepsilon_s-1)\,S_x(x)\,S_y(y)$, $S_x=\tfrac12[1-\tanh((x-x_s)/w)]$,
    $S_y=\tfrac12[\tanh((y-y_0)/w)-\tanh((y-y_1)/w)]$ (o 1). Traslación rígida en $x$:
    $\partial_{x_s}\varepsilon=-\partial_x\varepsilon$.
    """

    eps_s: float
    x_s: float
    w: float = 0.02
    y_range: tuple[float, float] | None = None

    def _sy(self, y: Arr, xp: ModuleType) -> Arr:
        if self.y_range is None:
            return 1.0 + 0.0 * y
        y0, y1 = self.y_range
        return 0.5 * (xp.tanh((y - y0) / self.w) - xp.tanh((y - y1) / self.w))

    def __call__(self, x: Arr, y: Arr, xp: ModuleType = np) -> Arr:
        return 1.0 + (self.eps_s - 1.0) * _step(x - self.x_s, self.w, xp) * self._sy(y, xp)

    def d_dx(self, x: Arr, y: Arr, xp: ModuleType = np) -> Arr:
        sech2 = 1.0 / xp.cosh((x - self.x_s) / self.w) ** 2
        return -(self.eps_s - 1.0) * 0.5 * sech2 / self.w * self._sy(y, xp)

    def interface(self) -> Interface | None:
        return None


@dataclass(frozen=True)
class Cylinder:
    """S4: cilindro de radio $a$ y permitividad $c$ en vacío (discontinua, interfaz curva)."""

    eps_in: float
    xc: float = 0.5
    yc: float = 0.5
    a: float = 0.2

    def __call__(self, x: Arr, y: Arr, xp: ModuleType = np) -> Arr:
        return xp.where((x - self.xc) ** 2 + (y - self.yc) ** 2 < self.a**2, self.eps_in, 1.0)

    def interface(self) -> Interface | None:
        return Circle(self.xc, self.yc, self.a)


@dataclass(frozen=True)
class Checkerboard:
    r"""C12: tablero $N\times N$; $\varepsilon_a$ en las casillas con $\lfloor Nx\rfloor+\lfloor Ny\rfloor$ par y $\varepsilon_b$ en las impares.

    Las interfaces son rectas de la malla cuando $n$ es múltiplo de $N$: $\varepsilon$ es constante por elemento y la
    regla tensorial es exacta, así que no hacen falta celdas cortadas (`interface() = None`).
    """

    N: int
    eps_a: float
    eps_b: float

    def __call__(self, x: Arr, y: Arr, xp: ModuleType = np) -> Arr:
        parity = (xp.floor(self.N * x) + xp.floor(self.N * y)) % 2
        return xp.where(parity == 0, self.eps_a, self.eps_b)

    def interface(self) -> Interface | None:
        return None


@dataclass(frozen=True)
class SquareInclusion:
    r"""C14: rectángulo $[x_0,x_1]\times[y_0,y_1]$ con $\varepsilon=c$ en vacío (bordes alineados con mallas $n\in4\mathbb N$)."""

    eps_in: float
    x0: float = 0.25
    x1: float = 0.75
    y0: float = 0.25
    y1: float = 0.75

    def __call__(self, x: Arr, y: Arr, xp: ModuleType = np) -> Arr:
        inside = (x > self.x0) & (x < self.x1) & (y > self.y0) & (y < self.y1)
        return xp.where(inside, self.eps_in, 1.0)

    def interface(self) -> Interface | None:
        return None


@dataclass(frozen=True)
class DiskArray:
    r"""Arreglo de discos de radio $r$ y permitividad $c$ en una matriz $\varepsilon=1$ (interfaz `Circles`)."""

    eps_in: float
    centers: tuple[tuple[float, float], ...]
    r: float

    def __call__(self, x: Arr, y: Arr, xp: ModuleType = np) -> Arr:
        inside = (0.0 * x) > 1.0
        for xc, yc in self.centers:
            inside = inside | ((x - xc) ** 2 + (y - yc) ** 2 < self.r**2)
        return xp.where(inside, self.eps_in, 1.0)

    def interface(self) -> Interface | None:
        return Circles(self.centers, self.r)


# --------------------------------------------------------------------------------------------- 3D
@dataclass(frozen=True)
class Uniform3D:
    value: float = 1.0

    def __call__(self, x: Arr, y: Arr, z: Arr, xp: ModuleType = np) -> Arr:
        return self.value + 0.0 * x * y * z


@dataclass(frozen=True)
class ProductSine3D:
    r"""3D-b: $\varepsilon=1+\delta\sin2\pi x\sin2\pi y\sin2\pi z$."""

    delta: float = 0.2

    def __call__(self, x: Arr, y: Arr, z: Arr, xp: ModuleType = np) -> Arr:
        return 1.0 + self.delta * xp.sin(2 * np.pi * x) * xp.sin(2 * np.pi * y) * xp.sin(2 * np.pi * z)
