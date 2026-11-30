r"""Gauss–Seidel multicolor vectorizado y su versión estocástica (base del recocido).

Coloreado voraz del grafo de $K$: dentro de un color no hay acoplamientos, así que la
actualización de todos los nodos de un color a la vez es EXACTAMENTE Gauss–Seidel en el orden
por colores. Con el estencil Q1 de 9 puntos el coloreado interior es de 4 colores (paridad de
$(i,j)$); el rojo–negro del plan solo es válido para el estencil de 5 puntos (desviación D-E5-1).
Un barrido = un matvec equivalente. Convergencia: $\rho(G)=1-O(h^2)$, barridos $\propto n^2$.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from .base import Budget, LinearSystem, Trace


def greedy_coloring(K: sp.csr_matrix) -> NDArray[np.int64]:
    """Coloreado voraz en orden natural (bucle O(nnz) sobre CSR)."""
    n = K.shape[0]
    color = np.full(n, -1, dtype=np.int64)
    indptr, indices = K.indptr, K.indices
    for i in range(n):
        used = set(color[indices[indptr[i]:indptr[i + 1]]].tolist())
        c = 0
        while c in used:
            c += 1
        color[i] = c
    return color


@dataclass(frozen=True)
class ColorBlocks:
    idx: tuple[NDArray, ...]
    rows: tuple[sp.csr_matrix, ...]
    diag: tuple[NDArray, ...]


def color_blocks(K: sp.csr_matrix) -> ColorBlocks:
    col = greedy_coloring(K)
    idx = tuple(np.flatnonzero(col == c) for c in range(col.max() + 1))
    d = K.diagonal()
    return ColorBlocks(idx, tuple(K[i] for i in idx), tuple(d[i] for i in idx))


@dataclass(frozen=True)
class GaussSeidel:
    check_every: int = 1
    name: str = "Gauss–Seidel"

    def solve(self, system: LinearSystem, x0: NDArray, budget: Budget) -> Trace:
        K, b = system.K, system.rhs
        cb = color_blocks(K)
        nb = float(np.linalg.norm(b)) or 1.0
        t0 = time.perf_counter()
        x = x0.astype(float).copy()
        rec: dict[str, list] = {"x": [], "k": [], "t": [], "res": [], "J": []}

        def record(k: int, r: NDArray) -> None:
            rec["x"].append(x.copy())
            rec["k"].append(k)
            rec["t"].append(time.perf_counter() - t0)
            rec["res"].append(float(np.linalg.norm(r)) / nb)
            rec["J"].append(system.value_from_residual(x, r))

        r = b - K @ x
        record(0, r)
        converged, k = rec["res"][-1] <= budget.rtol, 0
        while not converged and k < budget.max_iters:
            for i, R, d in zip(cb.idx, cb.rows, cb.diag):
                x[i] += (b[i] - R @ x) / d
            k += 1
            if k % self.check_every == 0 or k % budget.record_every == 0:
                r = b - K @ x
                converged = float(np.linalg.norm(r)) <= budget.rtol * nb
                if converged or k % budget.record_every == 0:
                    record(k, r)
        if rec["k"][-1] != k:
            record(k, b - K @ x)
        ks = np.array(rec["k"])
        return Trace(tuple(rec["x"]), ks, ks.copy(), np.array(rec["t"]), np.array(rec["res"]), np.array(rec["J"]), converged)
