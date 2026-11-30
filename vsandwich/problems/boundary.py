r"""Condiciones de frontera en $\partial\Omega$, $\Omega=[0,1]^2$, lado por lado.

Lados en orden antihorario (sentido de la tangente $\boldsymbol\tau$): bottom ($y=0$), right ($x=1$),
top ($y=1$), left ($x=0$). Cada lado es Dirichlet ($\varphi=g$) o Neumann homogéneo
($\mathbf D\cdot\mathbf n=\sigma_b=0$). Alcance: los casos del plan solo usan $\sigma_b=0$ con
$\mathbf D_p\cdot\mathbf n=0$ en $\Gamma_N$; el término $-\frac1{4\pi}\int_{\Gamma_N}\sigma_b\varphi$ de $L$ se
anula y no se implementa un $\sigma_b\neq0$ (se valida en `Problem`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

import numpy as np

Side = Literal["bottom", "right", "top", "left"]
SIDES: tuple[Side, ...] = ("bottom", "right", "top", "left")
Arr = Any
DirichletData = Callable[[Arr, Arr], Arr]


def _zero(x: Arr, y: Arr) -> Arr:
    return 0.0 * x * y


@dataclass(frozen=True)
class Dirichlet:
    g: DirichletData = _zero
    label: str = "0"


@dataclass(frozen=True)
class Neumann:
    r"""Neumann homogéneo: $\mathbf D\cdot\mathbf n=0$ (condición natural en $\varphi$, esencial en $\psi$)."""


SideBC = Dirichlet | Neumann


@dataclass(frozen=True)
class BoundaryConditions:
    bottom: SideBC = Dirichlet()
    right: SideBC = Dirichlet()
    top: SideBC = Dirichlet()
    left: SideBC = Dirichlet()

    def side(self, s: Side) -> SideBC:
        return getattr(self, s)

    def dirichlet_sides(self) -> tuple[Side, ...]:
        return tuple(s for s in SIDES if isinstance(self.side(s), Dirichlet))

    def neumann_components(self) -> tuple[tuple[Side, ...], ...]:
        r"""Componentes conexas de $\overline{\Gamma_N}$ (lados Neumann contiguos en el ciclo antihorario)."""
        neu = [isinstance(self.side(s), Neumann) for s in SIDES]
        if all(neu):
            return (SIDES,)
        start = neu.index(False)  # rotar para empezar en un lado Dirichlet
        comps: list[list[Side]] = []
        cur: list[Side] = []
        for k in range(1, 5):
            s = SIDES[(start + k) % 4]
            if neu[(start + k) % 4]:
                cur.append(s)
            elif cur:
                comps.append(cur)
                cur = []
        if cur:
            comps.append(cur)
        return tuple(tuple(c) for c in comps)

    @property
    def is_homogeneous_dirichlet(self) -> bool:
        return all(isinstance(self.side(s), Dirichlet) and self.side(s).label == "0" for s in SIDES)


def side_points(side: Side, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""Parametrización del lado con $t\in[0,1]$ en el sentido de $\boldsymbol\tau$ (antihorario)."""
    if side == "bottom":
        return t, np.zeros_like(t)
    if side == "right":
        return np.ones_like(t), t
    if side == "top":
        return 1.0 - t, np.ones_like(t)
    return np.zeros_like(t), 1.0 - t


def outward_normal(side: Side) -> tuple[float, float]:
    return {"bottom": (0.0, -1.0), "right": (1.0, 0.0), "top": (0.0, 1.0), "left": (-1.0, 0.0)}[side]
