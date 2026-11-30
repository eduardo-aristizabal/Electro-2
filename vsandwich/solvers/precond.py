"""Precondicionadores: Jacobi y ILU (SuperLU `spilu` como operador). Funciones puras de K."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .cg import Precond


def jacobi(K: sp.csr_matrix) -> Precond:
    dinv = 1.0 / K.diagonal()
    return lambda r: dinv * r


def ilu(K: sp.csr_matrix, drop_tol: float = 1e-4, fill_factor: float = 10.0) -> Precond:
    """ILU con umbral. K es SPD; ILU no es simétrico en general, pero con drop_tol pequeño el
    precondicionador es casi simétrico y PCG converge (se verifica en los tests)."""
    fac = spla.spilu(K.tocsc(), drop_tol=drop_tol, fill_factor=fill_factor)
    return lambda r: fac.solve(np.asarray(r))
