"""Utilidades compartidas por los tests (sin lógica de producción)."""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from vsandwich.benchmark.fits import loglog_slope
from vsandwich.fem.mesh2d import Mesh2D
from vsandwich.fem.certify import lower_value
from vsandwich.fem.primal import primal_system
from vsandwich.problems.problem import Problem
from vsandwich.quadrature.gauss import build_quadrature
from vsandwich.solvers.direct import solve_direct


def solve_primal(p: Problem, n: int, order: int = 6, level: int = 3) -> tuple[Mesh2D, NDArray]:
    m = Mesh2D(n)
    return m, solve_direct(primal_system(p, m, build_quadrature(n, order, p.dielectric.interface(), level)))


def certified_L(p: Problem, n: int) -> float:
    m, phi = solve_primal(p, n)
    return lower_value(p, m, build_quadrature(n, 12, p.dielectric.interface(), 6), phi)


__all__ = ["solve_primal", "certified_L", "loglog_slope", "np"]
