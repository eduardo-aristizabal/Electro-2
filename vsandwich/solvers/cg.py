r"""Gradiente conjugado (precondicionado) propio, con traza inmutable.

Para $Kx=b$ SPD, CG minimiza $\|x-x^*\|_K$ sobre $x_0+\mathcal K_k$; por tanto
$J(x_k)$ es monótona: $L_k$ no decreciente (primal) y $U_k$ no creciente (dual), y
$\|e_k\|_K\le2\big(\tfrac{\sqrt\kappa-1}{\sqrt\kappa+1}\big)^k\|e_0\|_K$ ($\kappa$ del sistema precondicionado).
Criterio de parada: $\|r_k\|\le\texttt{rtol}\,\|b\|$. Una iteración = 1 matvec. La energía de cada
registro se obtiene del residuo en $O(N)$ (`LinearSystem.value_from_residual`).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import NDArray

from .base import Budget, LinearSystem, Trace

Precond = Callable[[NDArray], NDArray]


@dataclass(frozen=True)
class CG:
    precond: Precond | None = None
    name: str = "CG"

    def solve(self, system: LinearSystem, x0: NDArray, budget: Budget) -> Trace:
        K, b = system.K, system.rhs
        M = self.precond if self.precond is not None else (lambda r: r)
        nb = float(np.linalg.norm(b)) or 1.0
        t0 = time.perf_counter()
        x = x0.astype(float).copy()
        r = b - K @ x
        z = M(r)
        p = z.copy()
        rz = float(r @ z)
        mv = 1
        rec: dict[str, list] = {"x": [], "k": [], "mv": [], "t": [], "res": [], "J": []}

        def record(k: int) -> None:
            rec["x"].append(x.copy())
            rec["k"].append(k)
            rec["mv"].append(mv)
            rec["t"].append(time.perf_counter() - t0)
            rec["res"].append(float(np.linalg.norm(r)) / nb)
            rec["J"].append(system.value_from_residual(x, r))

        record(0)
        converged = rec["res"][-1] <= budget.rtol
        k = 0
        while not converged and k < budget.max_iters:
            Kp = K @ p
            mv += 1
            alpha = rz / float(p @ Kp)
            x += alpha * p
            r -= alpha * Kp
            k += 1
            converged = float(np.linalg.norm(r)) <= budget.rtol * nb
            if converged or k % budget.record_every == 0:
                record(k)
            z = M(r)
            rz_new = float(r @ z)
            p = z + (rz_new / rz) * p
            rz = rz_new
        if rec["k"][-1] != k:
            record(k)
        return Trace(tuple(rec["x"]), np.array(rec["k"]), np.array(rec["mv"]), np.array(rec["t"]),
                     np.array(rec["res"]), np.array(rec["J"]), converged)
