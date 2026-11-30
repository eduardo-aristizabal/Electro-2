r"""Casos de estudio del plan como funciones puras que devuelven `Problem` (Sec. 4 y E1).

PB   problema base: disco suave $\varepsilon_{\max}=5$, dos gaussianas $q=1,-0.7$, $\sigma=0.08$.
S1a  manufacturada $\varepsilon=1$; S1b manufacturada $\varepsilon=1+\tfrac12\sin2\pi x\cos2\pi y$ ($W=\pi/16$ ambas).
S2   condensador de dos capas; S3a/S3b losa; S4 cilindro en campo uniforme.
C10  manufacturada con $\varepsilon=1+0.2\sin2\pi x\sin2\pi y$.
3D-a, 3D-b (Sec. 2.7).
Aplicaciones (docs/PLAN_APLICACIONES.md): tablero y discos (C12), carga frente a interfaz (C13), inclusión cuadrada (C14).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .boundary import BoundaryConditions, Dirichlet, Neumann
from .charges import (Gaussian2D, Gaussian3D, ManufacturedC10, ManufacturedS1b, NoCharge2D, SineCharge2D,
                      SineCharge3D, SumCharge2D, SumCharge3D)
from .dielectrics import (Checkerboard, Cylinder, DiskArray, ProductSine, ProductSine3D, SmoothDisk, SmoothSlab,
                          SquareInclusion, TwoLayer, Uniform, Uniform3D)
from .problem import Problem, Problem3D

Arr = Any

PB_CHARGES = SumCharge2D((Gaussian2D(1.0, 0.30, 0.35, 0.08), Gaussian2D(-0.7, 0.65, 0.60, 0.08)))
W_S1 = np.pi / 16
W_3DA = 3 * np.pi / 64


def pb(eps_max: float = 5.0) -> Problem:
    return Problem(SmoothDisk(eps_in=eps_max), PB_CHARGES, name=f"PB(eps_max={eps_max:g})")


def s1a(amplitude: float = 1.0) -> Problem:
    return Problem(Uniform(1.0), SineCharge2D(amplitude), name="S1a")


def s1b() -> Problem:
    return Problem(ProductSine(0.5, cos_y=True), ManufacturedS1b(), name="S1b")


def c10_perturbed() -> Problem:
    return Problem(ProductSine(0.2, cos_y=False), ManufacturedC10(), name="C10-pert")


def exact_s1(x: Arr, y: Arr) -> Arr:
    return np.sin(np.pi * x) * np.sin(np.pi * y)


@dataclass(frozen=True)
class _Plate:
    V: float

    def __call__(self, x: Arr, y: Arr) -> Arr:
        return self.V + 0.0 * x * y


def capacitor_bc(V: float = 1.0) -> BoundaryConditions:
    r"""Placas $y=0$ ($\varphi=0$) e $y=1$ ($\varphi=V$); paredes laterales Neumann ($\mathbf D\cdot\mathbf n=0$)."""
    return BoundaryConditions(bottom=Dirichlet(), right=Neumann(), top=Dirichlet(_Plate(V), f"{V:g}"), left=Neumann())


def s2(a: float = 0.5, eps1: float = 1.0, eps2: float = 4.0, V: float = 1.0) -> Problem:
    return Problem(TwoLayer(eps1, eps2, a), NoCharge2D(), capacitor_bc(V), name=f"S2(a={a:g})")


def s2_exact(a: float = 0.5, eps1: float = 1.0, eps2: float = 4.0, V: float = 1.0) -> float:
    r"""$\mathcal E_*=-\frac{V^2}{8\pi}\big(\frac a{\varepsilon_1}+\frac{1-a}{\varepsilon_2}\big)^{-1}$ (d = L_x = 1)."""
    return -V**2 / (8 * np.pi) / (a / eps1 + (1 - a) / eps2)


def s3a(x_s: float = 0.5, eps_s: float = 4.0, V: float = 1.0, w: float = 0.02) -> Problem:
    return Problem(SmoothSlab(eps_s, x_s, w), NoCharge2D(), capacitor_bc(V), name=f"S3a(x_s={x_s:g})")


def s3a_force(eps_s: float = 4.0, V: float = 1.0, d: float = 1.0) -> float:
    r"""$F=\tfrac12V^2\,dC/dx_s=(\varepsilon-1)V^2/(8\pi d)$ (por unidad de longitud en z)."""
    return (eps_s - 1) * V**2 / (8 * np.pi * d)


def s3b(x_s: float = 0.5, eps_s: float = 4.0, V: float = 1.0, w: float = 0.02) -> Problem:
    r"""Losa de espesor 0.6 d en $y\in[0.2,0.8]$ (decisión R4)."""
    return Problem(SmoothSlab(eps_s, x_s, w, y_range=(0.2, 0.8)), NoCharge2D(), capacitor_bc(V), name=f"S3b(x_s={x_s:g})")


@dataclass(frozen=True)
class CylinderField:
    r"""Solución exacta en el plano infinito: $E_0\hat x$ uniforme lejos, cilindro $\varepsilon=c$, radio $a$.

    $\varphi_{\rm in}=-\frac{2E_0}{c+1}x'$, $\varphi_{\rm out}=-E_0x'\big(1-\frac{c-1}{c+1}\frac{a^2}{r^2}\big)$.
    """

    c: float
    a: float = 0.2
    E0: float = 1.0
    xc: float = 0.5
    yc: float = 0.5

    def __call__(self, x: Arr, y: Arr) -> Arr:
        xp_, yp_ = x - self.xc, y - self.yc
        r2 = xp_**2 + yp_**2
        k = (self.c - 1) / (self.c + 1)
        inside = -2 * self.E0 / (self.c + 1) * xp_
        outside = -self.E0 * xp_ * (1 - k * self.a**2 / np.where(r2 > 0, r2, 1.0))
        return np.where(r2 < self.a**2, inside, outside)

    def grad_out(self, x: Arr, y: Arr) -> tuple[Arr, Arr]:
        r"""$\nabla\varphi_{\rm out}$ (fuera del cilindro)."""
        xp_, yp_ = x - self.xc, y - self.yc
        r2 = xp_**2 + yp_**2
        k = (self.c - 1) / (self.c + 1) * self.a**2
        gx = -self.E0 * (1 - k / r2 + 2 * k * xp_**2 / r2**2)
        gy = -self.E0 * (2 * k * xp_ * yp_ / r2**2)
        return gx, gy

    @property
    def E_inside(self) -> float:
        return 2 * self.E0 / (self.c + 1)


def s4(c: float, a: float = 0.2, E0: float = 1.0) -> Problem:
    g = CylinderField(c, a, E0)
    d = Dirichlet(g, f"cyl(c={c:g})")
    return Problem(Cylinder(c, 0.5, 0.5, a), NoCharge2D(), BoundaryConditions(d, d, d, d), name=f"S4(c={c:g})")


def magnetic_current() -> SumCharge2D:
    """C8': $j/c$ = dos gaussianas (mismas posiciones que PB)."""
    return PB_CHARGES


def case_3d_a() -> Problem3D:
    return Problem3D(Uniform3D(1.0), SineCharge3D(), name="3D-a")


def case_3d_b() -> Problem3D:
    q = SumCharge3D((Gaussian3D(1.0, 0.3, 0.35, 0.4, 0.1), Gaussian3D(-0.7, 0.65, 0.6, 0.55, 0.1)))
    return Problem3D(ProductSine3D(0.2), q, name="3D-b")


# ------------------------------------------------------------------- aplicaciones C12–C14 (PLAN_APLICACIONES)
def eps_eff_interval(L: float, U: float, V: float = 1.0) -> tuple[float, float]:
    r"""$\varepsilon_{\rm eff}\in[-8\pi U/V^2,\,-8\pi L/V^2]$ en el condensador unidad ($\mathcal E_*=-\varepsilon_{\rm eff}V^2/8\pi$)."""
    return -8 * np.pi * U / V**2, -8 * np.pi * L / V**2


def checkerboard(N: int, c: float, V: float = 1.0) -> Problem:
    """C12: tablero N x N de casillas eps = 1 y eps = c entre placas (laterales Neumann)."""
    return Problem(Checkerboard(N, 1.0, c), NoCharge2D(), capacitor_bc(V), name=f"tablero(N={N},c={c:g})")


def disk_array(f: float, c: float, m: int = 3, V: float = 1.0) -> Problem:
    r"""Arreglo cuadrado m x m de discos ($\pi r^2m^2=f$) centrados en sus celdas, entre placas."""
    r = float(np.sqrt(f / np.pi) / m)
    centers = tuple(((i + 0.5) / m, (j + 0.5) / m) for i in range(m) for j in range(m))
    return Problem(DiskArray(c, centers, r), NoCharge2D(), capacitor_bc(V), name=f"discos(f={f:g},c={c:g})")


INTERFACE_Y = 0.5
IMAGE_SIGMA = 0.02


def image_charge(eps: float, d: float, side: str, sigma: float = IMAGE_SIGMA, q: float = 1.0) -> Problem:
    r"""C13: dieléctrico $\varepsilon$ en $y<\tfrac12$, vacío arriba; carga gaussiana a distancia $d$ de la interfaz.

    `side="vacuum"`: carga en $y=\tfrac12+d$ (vacío frente a $\varepsilon$); `side="medium"`: carga en $y=\tfrac12-d$
    (dentro de $\varepsilon$). Caja conectada a tierra. `eps = 1` da el medio uniforme de referencia.
    """
    y0 = INTERFACE_Y + d if side == "vacuum" else INTERFACE_Y - d
    diel = Uniform(1.0) if eps == 1.0 else TwoLayer(eps, 1.0, INTERFACE_Y)
    return Problem(diel, Gaussian2D(q, 0.5, y0, sigma), name=f"imagen(eps={eps:g},d={d:g},{side})")


@dataclass(frozen=True)
class _UniformField:
    E0: float

    def __call__(self, x: Arr, y: Arr) -> Arr:
        return -self.E0 * x + 0.0 * y


def uniform_field_bc(E0: float = 1.0) -> BoundaryConditions:
    r"""Campo uniforme $E_0\hat x$: $\varphi=-E_0x$ en todo $\partial\Omega$ (dato bilineal: traza exacta)."""
    d = Dirichlet(_UniformField(E0), f"-{E0:g}x")
    return BoundaryConditions(d, d, d, d)


def square_inclusion(c: float, E0: float = 1.0) -> Problem:
    r"""C14: cuadrado $[0.25,0.75]^2$ con $\varepsilon=c$ en campo uniforme (alineado con mallas $n\in4\mathbb N$)."""
    return Problem(SquareInclusion(c), NoCharge2D(), uniform_field_bc(E0), name=f"cuadrado(c={c:g})")


def disk_inclusion(c: float, area: float = 0.25, E0: float = 1.0) -> Problem:
    """Disco de la misma área que el cuadrado de C14 (comparación de polarizabilidades)."""
    return Problem(Cylinder(c, 0.5, 0.5, float(np.sqrt(area / np.pi))), NoCharge2D(), uniform_field_bc(E0),
                   name=f"disco(c={c:g})")
