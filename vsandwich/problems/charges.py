r"""Densidades de carga libre y soluciones particulares locales de $\nabla\cdot\mathbf D_p=4\pi\rho$.

Una sola implementación de $\mathbf D_p$ sirve al FEM y al Ritz neuronal (Sec. 2.4): las funciones
solo usan operaciones elementales que existen tanto en NumPy como en `jax.numpy`; el módulo de
arrays se pasa con `xp` (por defecto NumPy). Todas aceptan argumentos complejos (paso complejo en
los tests).

2D, gaussiana de carga $q$ (por unidad de longitud) en $\mathbf r_0$:
    $\rho=\frac{q}{2\pi\sigma^2}e^{-r^2/2\sigma^2}$,
    $\mathbf D_p=\frac{2q(1-e^{-r^2/2\sigma^2})}{r^2}(\mathbf r-\mathbf r_0)$, límite $r\to0$: $q(\mathbf r-\mathbf r_0)/\sigma^2$.
3D, gaussiana:
    $\rho=\frac{q}{(2\pi)^{3/2}\sigma^3}e^{-r^2/2\sigma^2}$,
    $D_r=\frac{q}{r^2}\big[\mathrm{erf}(r/\sqrt2\sigma)-\sqrt{2/\pi}\,(r/\sigma)e^{-r^2/2\sigma^2}\big]$,
    límite $r\to0$: $\frac{4\pi}{3}\rho(0)\,r$.
Manufacturadas: $\mathbf D_p=(4\pi\int_0^x\rho\,dx',0[,0])$ en forma cerrada (derivada con sympy;
la divergencia se comprueba en tests/test_e1_problems.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from types import ModuleType
from typing import Any, Protocol, runtime_checkable

import numpy as np
from scipy.special import erf as _np_erf

Arr = Any  # numpy.ndarray o jax.Array

_SMALL_R2 = 1e-12  # por debajo se usa el desarrollo de Taylor (error relativo O(r^2/sigma^2) * 1e-12)


@runtime_checkable
class Charge(Protocol):
    def density(self, x: Arr, y: Arr, xp: ModuleType = np) -> Arr: ...
    def particular_flux(self, x: Arr, y: Arr, xp: ModuleType = np) -> tuple[Arr, Arr]: ...
    @property
    def total(self) -> float: ...


@runtime_checkable
class Charge3D(Protocol):
    def density(self, x: Arr, y: Arr, z: Arr, xp: ModuleType = np) -> Arr: ...
    def particular_flux(self, x: Arr, y: Arr, z: Arr, xp: ModuleType = np) -> tuple[Arr, Arr, Arr]: ...
    @property
    def total(self) -> float: ...


# --------------------------------------------------------------------------------------------- 2D
@dataclass(frozen=True)
class Gaussian2D:
    """Gaussiana normalizada: `q` es la CARGA total por unidad de longitud (no la amplitud)."""

    q: float
    x0: float
    y0: float
    sigma: float

    def density(self, x: Arr, y: Arr, xp: ModuleType = np) -> Arr:
        r2 = (x - self.x0) ** 2 + (y - self.y0) ** 2
        return self.q / (2 * np.pi * self.sigma**2) * xp.exp(-r2 / (2 * self.sigma**2))

    def particular_flux(self, x: Arr, y: Arr, xp: ModuleType = np) -> tuple[Arr, Arr]:
        rx, ry = x - self.x0, y - self.y0
        r2 = rx * rx + ry * ry
        s2 = self.sigma**2
        small = xp.abs(r2) < _SMALL_R2 * s2
        safe = xp.where(small, 1.0, r2)
        fac = xp.where(small, self.q / s2 * (1.0 - r2 / (4 * s2)), -2.0 * self.q * xp.expm1(-r2 / (2 * s2)) / safe)
        return fac * rx, fac * ry

    @property
    def total(self) -> float:
        return self.q


@dataclass(frozen=True)
class SumCharge2D:
    parts: tuple[Charge, ...]

    def density(self, x: Arr, y: Arr, xp: ModuleType = np) -> Arr:
        return sum((p.density(x, y, xp) for p in self.parts), start=0.0 * x * y)

    def particular_flux(self, x: Arr, y: Arr, xp: ModuleType = np) -> tuple[Arr, Arr]:
        fx, fy = 0.0 * x * y, 0.0 * x * y
        for p in self.parts:
            px, py = p.particular_flux(x, y, xp)
            fx, fy = fx + px, fy + py
        return fx, fy

    @property
    def total(self) -> float:
        return float(sum(p.total for p in self.parts))


@dataclass(frozen=True)
class ScaledCharge:
    r"""$\lambda\rho$ con $\mathbf D_p\to\lambda\mathbf D_p$ (invariante $W\to\lambda^2W$)."""

    base: Charge
    lam: float

    def density(self, x: Arr, y: Arr, xp: ModuleType = np) -> Arr:
        return self.lam * self.base.density(x, y, xp)

    def particular_flux(self, x: Arr, y: Arr, xp: ModuleType = np) -> tuple[Arr, Arr]:
        fx, fy = self.base.particular_flux(x, y, xp)
        return self.lam * fx, self.lam * fy

    @property
    def total(self) -> float:
        return self.lam * self.base.total


@dataclass(frozen=True)
class NoCharge2D:
    def density(self, x: Arr, y: Arr, xp: ModuleType = np) -> Arr:
        return 0.0 * x * y

    def particular_flux(self, x: Arr, y: Arr, xp: ModuleType = np) -> tuple[Arr, Arr]:
        return 0.0 * x * y, 0.0 * x * y

    @property
    def total(self) -> float:
        return 0.0


@dataclass(frozen=True)
class SineCharge2D:
    r"""S1a: $\varepsilon=1$, $\varphi=\sin\pi x\sin\pi y$, $\rho=\frac{\pi}{2}\varphi$, $W=\pi/16$.

    $D_{p,x}=4\pi\int_0^x\rho=2\pi(1-\cos\pi x)\sin\pi y$, $D_{p,y}=0$.
    """

    amplitude: float = 1.0  # escala lineal de rho (invariantes de escala)

    def density(self, x: Arr, y: Arr, xp: ModuleType = np) -> Arr:
        return self.amplitude * 0.5 * np.pi * xp.sin(np.pi * x) * xp.sin(np.pi * y)

    def particular_flux(self, x: Arr, y: Arr, xp: ModuleType = np) -> tuple[Arr, Arr]:
        return self.amplitude * 2 * np.pi * (1 - xp.cos(np.pi * x)) * xp.sin(np.pi * y), 0.0 * x * y

    @property
    def total(self) -> float:
        return self.amplitude * 2.0 / np.pi


@dataclass(frozen=True)
class ManufacturedS1b:
    r"""S1b: $\varepsilon=1+\tfrac12\sin2\pi x\cos2\pi y$, $\varphi=\sin\pi x\sin\pi y$ (sympy), $W=\pi/16$.

    $\rho=\frac{\pi}{4}\sin\pi y\,[-12s_x^2s_y^2c_x+8s_x^2c_x+2s_x+2s_y^2c_x-c_x]$,
    $D_{p,x}=\frac{\pi}{3}\sin\pi y\,[-12s_x^3s_y^2+8s_x^3+6s_xs_y^2-3s_x-6c_x+6]$,
    con $s_x=\sin\pi x$, $c_x=\cos\pi x$, $s_y=\sin\pi y$.
    """

    def density(self, x: Arr, y: Arr, xp: ModuleType = np) -> Arr:
        sx, cx, sy = xp.sin(np.pi * x), xp.cos(np.pi * x), xp.sin(np.pi * y)
        return np.pi / 4 * sy * (-12 * sx**2 * sy**2 * cx + 8 * sx**2 * cx + 2 * sx + 2 * sy**2 * cx - cx)

    def particular_flux(self, x: Arr, y: Arr, xp: ModuleType = np) -> tuple[Arr, Arr]:
        sx, cx, sy = xp.sin(np.pi * x), xp.cos(np.pi * x), xp.sin(np.pi * y)
        dx = np.pi / 3 * sy * (-12 * sx**3 * sy**2 + 8 * sx**3 + 6 * sx * sy**2 - 3 * sx - 6 * cx + 6)
        return dx, 0.0 * x * y

    @property
    def total(self) -> float:
        # int_Omega rho = -(1/4pi) oint eps d_n phi = 2/pi (int_0^1 sin(2 pi x) sin(pi x) dx = 0).
        return 2.0 / np.pi


@dataclass(frozen=True)
class ManufacturedC10:
    r"""C10, variación pequeña: $\varepsilon=1+0.2\sin2\pi x\sin2\pi y$, $\varphi=\sin\pi x\sin\pi y$ (sympy).

    $D_{p,x}=2\pi\big[\sin\pi y-\tfrac1{40}\sin\pi(x-3y)+\tfrac{19}{40}\sin\pi(x-y)-\tfrac{21}{40}\sin\pi(x+y)
    -\tfrac1{40}\sin\pi(x+3y)+\tfrac1{40}\sin\pi(3x-3y)-\tfrac1{120}\sin\pi(3x-y)-\tfrac1{120}\sin\pi(3x+y)
    +\tfrac1{40}\sin\pi(3x+3y)\big]$.
    """

    def density(self, x: Arr, y: Arr, xp: ModuleType = np) -> Arr:
        sx, cx, sy, cy = xp.sin(np.pi * x), xp.cos(np.pi * x), xp.sin(np.pi * y), xp.cos(np.pi * y)
        return np.pi / 10 * (4 * sx**2 * sy**2 * cx * cy - 4 * sx**2 * cx * cy**3 + 2 * sx**2 * cx * cy
                             + 5 * sx * sy - 4 * sy**2 * cx**3 * cy + 2 * sy**2 * cx * cy)

    def particular_flux(self, x: Arr, y: Arr, xp: ModuleType = np) -> tuple[Arr, Arr]:
        s = lambda a, b: xp.sin(np.pi * (a * x + b * y))  # noqa: E731
        dx = 2 * np.pi * (xp.sin(np.pi * y) - s(1, -3) / 40 + 19 * s(1, -1) / 40 - 21 * s(1, 1) / 40 - s(1, 3) / 40
                          + s(3, -3) / 40 - s(3, -1) / 120 - s(3, 1) / 120 + s(3, 3) / 40)
        return dx, 0.0 * x * y

    @property
    def total(self) -> float:
        # eps = 1 en todo el borde => int_Omega rho = -(1/4pi) oint d_n phi = 2/pi.
        return 2.0 / np.pi


# --------------------------------------------------------------------------------------------- 3D
def _erf(xp: ModuleType, v: Arr) -> Arr:
    if xp is np:
        return _np_erf(v)
    from jax.scipy.special import erf  # pragma: no cover

    return erf(v)


@dataclass(frozen=True)
class Gaussian3D:
    q: float
    x0: float
    y0: float
    z0: float
    sigma: float

    def density(self, x: Arr, y: Arr, z: Arr, xp: ModuleType = np) -> Arr:
        r2 = (x - self.x0) ** 2 + (y - self.y0) ** 2 + (z - self.z0) ** 2
        return self.q / ((2 * np.pi) ** 1.5 * self.sigma**3) * xp.exp(-r2 / (2 * self.sigma**2))

    def particular_flux(self, x: Arr, y: Arr, z: Arr, xp: ModuleType = np) -> tuple[Arr, Arr, Arr]:
        rx, ry, rz = x - self.x0, y - self.y0, z - self.z0
        r2 = rx * rx + ry * ry + rz * rz
        s = self.sigma
        small = r2 < 1e-6 * s * s
        r = xp.sqrt(xp.where(small, 1.0, r2))
        u = r / s
        enclosed = self.q * (_erf(xp, u / np.sqrt(2.0)) - np.sqrt(2.0 / np.pi) * u * xp.exp(-0.5 * u * u))
        rho0 = self.q / ((2 * np.pi) ** 1.5 * s**3)
        # D = (Q(r)/r^3) (r - r0); serie: Q(r)/r^3 = (4pi/3) rho0 (1 - 3 r^2 / (10 s^2) + ...)
        fac = xp.where(small, 4 * np.pi / 3 * rho0 * (1 - 0.3 * r2 / (s * s)), enclosed / (r * r * r))
        return fac * rx, fac * ry, fac * rz

    @property
    def total(self) -> float:
        return self.q


@dataclass(frozen=True)
class SumCharge3D:
    parts: tuple[Charge3D, ...]

    def density(self, x: Arr, y: Arr, z: Arr, xp: ModuleType = np) -> Arr:
        return sum((p.density(x, y, z, xp) for p in self.parts), start=0.0 * x * y * z)

    def particular_flux(self, x: Arr, y: Arr, z: Arr, xp: ModuleType = np) -> tuple[Arr, Arr, Arr]:
        out = [0.0 * x * y * z] * 3
        for p in self.parts:
            out = [a + b for a, b in zip(out, p.particular_flux(x, y, z, xp))]
        return out[0], out[1], out[2]

    @property
    def total(self) -> float:
        return float(sum(p.total for p in self.parts))


@dataclass(frozen=True)
class SineCharge3D:
    r"""3D-a: $\varphi=\sin\pi x\sin\pi y\sin\pi z$, $\rho=\frac{3\pi}{4}\varphi$, $W=3\pi/64$.

    $D_{p,x}=3\pi(1-\cos\pi x)\sin\pi y\sin\pi z$.
    """

    def density(self, x: Arr, y: Arr, z: Arr, xp: ModuleType = np) -> Arr:
        return 0.75 * np.pi * xp.sin(np.pi * x) * xp.sin(np.pi * y) * xp.sin(np.pi * z)

    def particular_flux(self, x: Arr, y: Arr, z: Arr, xp: ModuleType = np) -> tuple[Arr, Arr, Arr]:
        zero = 0.0 * x * y * z
        return 3 * np.pi * (1 - xp.cos(np.pi * x)) * xp.sin(np.pi * y) * xp.sin(np.pi * z), zero, zero

    @property
    def total(self) -> float:
        return 0.75 * np.pi * (2 / np.pi) ** 3
