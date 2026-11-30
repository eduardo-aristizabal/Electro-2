"""Solver directo disperso (factorización LU de SuperLU; K es SPD)."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse.linalg as spla
from numpy.typing import NDArray

from .base import Budget, LinearSystem, Trace


@dataclass(frozen=True)
class Direct:
    name: str = "directo"

    def solve(self, system: LinearSystem, x0: NDArray | None = None, budget: Budget = Budget()) -> Trace:
        t0 = time.perf_counter()
        x = spla.splu(system.K.tocsc()).solve(system.rhs)
        dt = time.perf_counter() - t0
        r = system.rhs - system.K @ x
        nb = np.linalg.norm(system.rhs)
        return Trace((x,), np.array([1]), np.array([0]), np.array([dt]),
                     np.array([np.linalg.norm(r) / nb if nb > 0 else 0.0]),
                     np.array([system.value_from_residual(x, r)]), True)


def solve_direct(system: LinearSystem) -> NDArray:
    """Campo nodal completo de la solución discreta exacta."""
    return system.expand(Direct().solve(system).final)
