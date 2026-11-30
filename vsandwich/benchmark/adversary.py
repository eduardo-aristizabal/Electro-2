r"""Ataque adversario a la certificación (C1a).

El adversario optimiza DIRECTAMENTE el funcional evaluado con la cuadratura de certificación
primaria (el peor caso: conoce los nodos), con ascenso (L) o descenso (U) de gradiente acelerado
de Nesterov y paso $1/\lambda_{\max}$; después las cotas se recalculan con ambas cuadraturas de
certificación (por tanto con $\delta_q$). Si la cuadratura fuese explotable, $L$ superaría a
$U_{\rm ref}$ o $U$ caería por debajo de $L_{\rm ref}$.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse.linalg as spla
from numpy.typing import NDArray

from ..solvers.base import LinearSystem


def nesterov(system: LinearSystem, x0: NDArray, steps: int) -> NDArray:
    r"""Optimiza $J(x)=c_0+\frac{s}{8\pi}(2b^\top x-x^\top Kx)$ en la dirección favorable a romper la cota."""
    lmax = float(spla.eigsh(system.K, k=1, which="LA", return_eigenvectors=False)[0])
    eta = 1.0 / lmax
    x, y, t = x0.copy(), x0.copy(), 1.0
    for _ in range(steps):
        # dJ/dx = (s / 4 pi)(b - Kx): avanzar según b - Kx es ascenso de L (s=+1) y descenso de U (s=-1)
        x_new = y + eta * (system.rhs - system.K @ y)
        t_new = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
        y = x_new + (t - 1) / t_new * (x_new - x)
        x, t = x_new, t_new
    return x
