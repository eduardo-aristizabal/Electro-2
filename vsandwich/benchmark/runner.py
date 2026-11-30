"""Orquestación de experimentos: resolver (directo) + certificar, con tiempos medidos."""
from __future__ import annotations

import time
from dataclasses import dataclass

from numpy.typing import NDArray

from ..fem.certify import Bounds, bounds, cert_quadrature
from ..fem.dual_stream import dual_system
from ..fem.mesh2d import Mesh2D
from ..fem.primal import primal_system
from ..problems.problem import Problem
from ..quadrature.gauss import build_quadrature
from ..solvers.base import LinearSystem
from ..solvers.direct import solve_direct


@dataclass(frozen=True)
class Solved:
    problem: Problem
    mesh: Mesh2D
    sys_p: LinearSystem
    sys_d: LinearSystem
    phi: NDArray
    psi: NDArray
    bounds: Bounds
    solve_seconds: float
    certify_seconds: float


def build_systems(problem: Problem, n: int, order: int = 6, level: int = 3) -> tuple[Mesh2D, LinearSystem, LinearSystem]:
    m = Mesh2D(n)
    q = build_quadrature(n, order, problem.dielectric.interface(), level)
    return m, primal_system(problem, m, q), dual_system(problem, m, q)


def certified_direct(problem: Problem, n: int, order: int = 6, level: int = 3) -> Solved:
    """Resuelve con cuadratura de `order`/`level` y certifica con (12, 16)/(6, 7) independientes."""
    t0 = time.perf_counter()
    m, sp_, sd = build_systems(problem, n, order, level)
    phi, psi = solve_direct(sp_), solve_direct(sd)
    t1 = time.perf_counter()
    B = bounds(problem, m, cert_quadrature(problem, n), phi, psi)
    t2 = time.perf_counter()
    return Solved(problem, m, sp_, sd, phi, psi, B, t1 - t0, t2 - t1)
