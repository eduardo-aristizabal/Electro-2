r"""Dualidad magnética (C8′), de las ecs. (11.3)–(11.4) de Schwinger, en 2D con $\mathbf j=j\hat z$.

$E_{\rm mag}[\mathbf A,\mathbf B]=\int\big[-\tfrac1c\mathbf j\cdot\mathbf A+\tfrac1{4\pi}(\mathbf B\cdot\nabla\times\mathbf A-\tfrac12B^2)\big]$, $A|_{\partial\Omega}=0$.
- Restricción $\mathbf B=\nabla\times\mathbf A$: $E_{\rm mag}[A]=\int[-\tfrac1cjA+\tfrac1{8\pi}|\nabla A|^2]$, convexo ⇒ MÍNIMO.
- Restricción $\nabla\times\mathbf B=4\pi\mathbf j/c$: $E_{\rm mag}[\mathbf B]=-\int B^2/8\pi$ ⇒ MÁXIMO.
- $E^*_{\rm mag}=-W_{\rm mag}$, luego $-E_{\rm mag}[A_h]\le W_{\rm mag}\le\int B_h^2/8\pi$ y
  $E_{\rm mag}[A]-E_{\rm mag}[\mathbf B]=\frac1{8\pi}\int|\mathbf B-\nabla\times\mathbf A|^2$.

Isomorfismo con el código eléctrico (se REUTILIZAN los ensambladores): $\rho\leftrightarrow j/c$,
$\varphi\leftrightarrow A$, $\varepsilon\leftrightarrow1/\mu$, $\mathbf D\leftrightarrow(H_y,-H_x)$, i.e. $\mathbf H=(-D_y,D_x)$, $\mathbf B=\mu\mathbf H$
(con $\mu=1$ es el $\mathbf D\leftrightarrow(B_y,-B_x)$ del plan; con $\mu\ne1$ el vínculo dual es $\nabla\times\mathbf H=4\pi\mathbf j/c$
y $E_{\rm mag}[\mathbf H]=-\int\mu H^2/8\pi=-\int\mathbf B\cdot\mathbf H/8\pi$); entonces
$E_{\rm mag}[A]=-L[\varphi{=}A]$ y $E_{\rm mag}[\mathbf B]=-U[\mathbf D]$. Las funciones de abajo evalúan las
fórmulas magnéticas DIRECTAMENTE (no vía L, U) para que la comprobación del isomorfismo no sea circular.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import ModuleType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .benchmark.runner import Solved, certified_direct
from .fem.assemble2d import eval_q1
from .fem.certify import cert_quadrature
from .fem.dual_stream import flux_field
from .fem.mesh2d import Mesh2D
from .problems.charges import Charge
from .problems.dielectrics import Dielectric, Uniform
from .problems.problem import Problem
from .quadrature.cutcell import Interface
from .quadrature.gauss import Quadrature2D

EIGHT_PI = 8 * np.pi
Arr = Any


@dataclass(frozen=True)
class Reluctivity:
    r"""$1/\mu$ como 'permitividad' del problema equivalente."""

    mu: Dielectric

    def __call__(self, x: Arr, y: Arr, xp: ModuleType = np) -> Arr:
        return 1.0 / self.mu(x, y, xp)

    def interface(self) -> Interface | None:
        return self.mu.interface()


@dataclass(frozen=True)
class MagneticProblem:
    current: Charge                 # j/c (z), por unidad de longitud
    mu: Dielectric = Uniform(1.0)
    name: str = "C8'"

    def electric(self) -> Problem:
        return Problem(Reluctivity(self.mu), self.current, name=f"{self.name}->eléctrico")


def h_field(mp: MagneticProblem, mesh: Mesh2D, quad: Quadrature2D, b, psi: NDArray) -> tuple[NDArray, NDArray]:
    r"""$\mathbf H_h=(-D_y,D_x)$ con $\mathbf D_h=\mathbf D_p+\mathrm{rot}\,\psi_h$; cumple $\nabla\times\mathbf H_h=4\pi j/c$ exactamente."""
    dx, dy = flux_field(mp.electric(), mesh, quad, b, psi)
    return -dy, dx


def emag_A(mp: MagneticProblem, mesh: Mesh2D, quad: Quadrature2D, A: NDArray) -> float:
    r"""$E_{\rm mag}[A]=\int[-\tfrac1cjA+\tfrac1{8\pi\mu}|\nabla\times(A\hat z)|^2]$."""
    tot = 0.0
    for b in quad.blocks:
        X, Y = quad.points(b)
        v, ax, ay = eval_q1(mesh, quad, b, A)
        Bx, By = ay, -ax  # rot A
        tot += float(np.sum(quad.weights(b) * (-mp.current.density(X, Y) * v + (Bx**2 + By**2) / (EIGHT_PI * mp.mu(X, Y)))))
    return tot


def emag_B(mp: MagneticProblem, mesh: Mesh2D, quad: Quadrature2D, psi: NDArray) -> float:
    r"""$E_{\rm mag}[\mathbf B]=-\int\mathbf B\cdot\mathbf H/8\pi=-\int\mu H^2/8\pi$ ($\mathbf B=\mu\mathbf H$)."""
    tot = 0.0
    for b in quad.blocks:
        X, Y = quad.points(b)
        Hx, Hy = h_field(mp, mesh, quad, b, psi)
        tot -= float(np.sum(quad.weights(b) * mp.mu(X, Y) * (Hx**2 + Hy**2) / EIGHT_PI))
    return tot


def magnetic_gap(mp: MagneticProblem, mesh: Mesh2D, quad: Quadrature2D, A: NDArray, psi: NDArray) -> float:
    r"""$\frac1{8\pi}\int\mu^{-1}|\mathbf B_h-\nabla\times\mathbf A_h|^2$ con $\mathbf B_h=\mu\mathbf H_h$."""
    tot = 0.0
    for b in quad.blocks:
        X, Y = quad.points(b)
        _, ax, ay = eval_q1(mesh, quad, b, A)
        mu = mp.mu(X, Y)
        Hx, Hy = h_field(mp, mesh, quad, b, psi)
        tot += float(np.sum(quad.weights(b) * ((mu * Hx - ay) ** 2 + (mu * Hy + ax) ** 2) / (EIGHT_PI * mu)))
    return tot


@dataclass(frozen=True)
class MagneticBounds:
    W_lower: float   # -E_mag[A_h]
    W_upper: float   # int B_h . H_h / 8 pi
    E_A: float
    E_B: float
    gap_identity: float
    solved: Solved


def magnetic_bounds(mp: MagneticProblem, n: int) -> MagneticBounds:
    s = certified_direct(mp.electric(), n)
    q = cert_quadrature(s.problem, n).primary
    EA, EB = emag_A(mp, s.mesh, q, s.phi), emag_B(mp, s.mesh, q, s.psi)
    return MagneticBounds(-EA, -EB, EA, EB, magnetic_gap(mp, s.mesh, q, s.phi, s.psi), s)
