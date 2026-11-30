r"""Recocido simulado (Metropolis multicolor) sobre $E(x)=\tfrac12x^\top Kx-b^\top x$.

Por color (nodos sin acoplamiento mutuo) se propone $x_i\to x_i+d_i$, $d_i\sim\mathcal N(0,s_i^2)$, con
$\Delta E_i=d_i(Kx-b)_i+\tfrac12K_{ii}d_i^2$ exacto e independiente entre nodos del color, y se acepta
con probabilidad $\min(1,e^{-\Delta E_i/T})$. Enfriamiento geométrico $T_k=T_0(T_1/T_0)^{k/(N-1)}$ y
$s_i=2.4\sqrt{T_k/K_{ii}}$. A $T\to0$ es un Gauss–Seidel estocástico: el muestreador de Gibbs de la
gaussiana de precisión $K/T$, con tiempo de relajación $\propto\kappa$ (no $\sqrt\kappa$).
Escala de temperatura: $T=K_{\max}\,(\varphi_{\rm s}\,\tau)^2$ con $\tau:0.05\to10^{-5}$ y $\varphi_{\rm s}$ la
escala de la solución (oráculo: se da al recocido su MEJOR caso; desviación declarada D-E5-2).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .base import Budget, LinearSystem, Trace
from .stationary import color_blocks


@dataclass(frozen=True)
class Annealing:
    seed: int
    phi_scale: float
    tau0: float = 0.05
    tau1: float = 1e-5
    name: str = "Recocido"

    def solve(self, system: LinearSystem, x0: NDArray, budget: Budget) -> Trace:
        K, b = system.K, system.rhs
        cb = color_blocks(K)
        rng = np.random.default_rng(self.seed)
        kmax = float(K.diagonal().max())
        sweeps = budget.max_iters
        nb = float(np.linalg.norm(b)) or 1.0
        t0 = time.perf_counter()
        x = x0.astype(float).copy()
        rec: dict[str, list] = {"x": [], "k": [], "t": [], "res": [], "J": []}

        def record(k: int) -> None:
            r = b - K @ x
            rec["x"].append(x.copy())
            rec["k"].append(k)
            rec["t"].append(time.perf_counter() - t0)
            rec["res"].append(float(np.linalg.norm(r)) / nb)
            rec["J"].append(system.value_from_residual(x, r))

        record(0)
        for k in range(sweeps):
            T = kmax * (self.phi_scale * self.tau0 * (self.tau1 / self.tau0) ** (k / max(sweeps - 1, 1))) ** 2
            for i, R, d in zip(cb.idx, cb.rows, cb.diag):
                g = R @ x - b[i]
                step = rng.normal(0.0, 1.0, i.size) * 2.4 * np.sqrt(T / d)
                dE = step * g + 0.5 * d * step**2
                acc = (dE <= 0) | (rng.random(i.size) < np.exp(-np.clip(dE, 0, 700) / T))
                x[i] += np.where(acc, step, 0.0)
            if (k + 1) % budget.record_every == 0 or k + 1 == sweeps:
                record(k + 1)
        ks = np.array(rec["k"])
        return Trace(tuple(rec["x"]), ks, ks.copy(), np.array(rec["t"]), np.array(rec["res"]), np.array(rec["J"]), False)
