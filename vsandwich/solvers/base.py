r"""Contratos de solvers (Sec. 3): sistemas lineales SPD, presupuesto y trazas inmutables.

Todo sistema (primal o dual) es la condición de estacionariedad de un funcional cuadrático
$$J(x)=c_0+\frac{s}{8\pi}\big(2\,b^\top x-x^\top Kx\big),\qquad Kx=b,$$
con $s=+1$ para el primal ($J=L$, máximo) y $s=-1$ para el dual ($J=U$, mínimo). Con el residuo
$r=b-Kx$: $x^\top Kx=b^\top x-r^\top x$, luego
$$J(x)=c_0+\frac{s}{8\pi}\,(b^\top x+r^\top x)\qquad(O(N),\ \text{sin matvec extra}).$$
Este valor usa la cuadratura de RESOLUCIÓN; la certificación (fem/certify.py) recalcula las cotas
con una cuadratura independiente. El campo nodal completo es `lift + prolong @ x`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

EIGHT_PI = 8.0 * np.pi


@dataclass(frozen=True)
class LinearSystem:
    K: sp.csr_matrix
    rhs: NDArray
    prolong: sp.csr_matrix   # (n_nodes, n_dofs)
    lift: NDArray            # (n_nodes,)
    kind: Literal["primal", "dual"]
    const: float
    sign: int

    @property
    def n(self) -> int:
        return self.rhs.size

    def expand(self, x: NDArray) -> NDArray:
        return self.lift + self.prolong @ x

    def value(self, x: NDArray) -> float:
        return self.const + self.sign * (2 * self.rhs @ x - x @ (self.K @ x)) / EIGHT_PI

    def value_from_residual(self, x: NDArray, r: NDArray) -> float:
        return self.const + self.sign * (self.rhs @ x + r @ x) / EIGHT_PI


@dataclass(frozen=True)
class Budget:
    max_iters: int = 10_000
    rtol: float = 1e-8
    record_every: int = 1


@dataclass(frozen=True)
class Trace:
    """Historia de un solver. `iterates[k]` corresponde a la iteración `iters[k]`."""

    iterates: tuple[NDArray, ...]
    iters: NDArray
    matvecs: NDArray
    seconds: NDArray
    residuals: NDArray      # ||r|| / ||b|| en cada registro
    objective: NDArray      # J(x_k) desde el residuo (cuadratura de resolución)
    converged: bool

    @property
    def final(self) -> NDArray:
        return self.iterates[-1]


class Solver(Protocol):
    name: str

    def solve(self, system: LinearSystem, x0: NDArray, budget: Budget) -> Trace: ...
