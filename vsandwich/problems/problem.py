"""Problemas electrostáticos (contenedores inmutables)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .boundary import SIDES, BoundaryConditions, Neumann, outward_normal, side_points
from .charges import Charge, Charge3D
from .dielectrics import Dielectric, Dielectric3D


@dataclass(frozen=True)
class Problem:
    dielectric: Dielectric
    charge: Charge
    bc: BoundaryConditions = BoundaryConditions()
    name: str = ""

    def __post_init__(self) -> None:
        # Alcance (boundary.py): en Gamma_N se exige D_p . n = sigma_b = 0.
        t = np.linspace(0.0, 1.0, 33)
        for s in SIDES:
            if isinstance(self.bc.side(s), Neumann):
                x, y = side_points(s, t)
                dx, dy = self.charge.particular_flux(x, y)
                nx, ny = outward_normal(s)
                if np.max(np.abs(dx * nx + dy * ny)) > 1e-12:
                    raise ValueError(f"D_p . n != 0 en el lado Neumann '{s}' (fuera del alcance del plan)")


@dataclass(frozen=True)
class Problem3D:
    """3D en $[0,1]^3$ con Dirichlet homogéneo (Sec. 2.7)."""

    dielectric: Dielectric3D
    charge: Charge3D
    name: str = ""
