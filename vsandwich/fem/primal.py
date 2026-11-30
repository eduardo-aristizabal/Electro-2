r"""Discretización primal Q1 (Sec. 2.2).

$\varphi_h=\sum_a\varphi_aN_a$, $K_{ab}=\int\varepsilon\nabla N_a\cdot\nabla N_b$, $b_a=\int\rho N_a$. Con
$\varphi=(\varphi_F,\varphi_D)$, $\varphi_D=I_hg$ (interpolación nodal del dato de Dirichlet):
$$K_{FF}\varphi_F=4\pi b_F-K_{FD}\,g_D,\qquad L(\varphi)=b^\top\varphi-\frac{\varphi^\top K\varphi}{8\pi}.$$
Los nodos de $\Gamma_N$ son incógnitas (condición natural). En la forma de `LinearSystem`:
$L=c_0+\frac{1}{8\pi}(2\,\mathrm{rhs}^\top x-x^\top K_{FF}x)$, $c_0=b_D^\top g_D-\frac{g_D^\top K_{DD}g_D}{8\pi}$.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from ..problems.boundary import Dirichlet
from ..problems.problem import Problem
from ..quadrature.gauss import Quadrature2D
from ..solvers.base import EIGHT_PI, LinearSystem
from .assemble2d import load, stiffness
from .mesh2d import Mesh2D

FOUR_PI = 4.0 * np.pi


def dirichlet_data(problem: Problem, mesh: Mesh2D) -> tuple[NDArray, NDArray]:
    r"""Nodos de $\Gamma_D$ (sin repetir) y valores nodales $g(\mathbf x_a)$."""
    x, y = mesh.xy
    nodes, vals = [], []
    for s in problem.bc.dirichlet_sides():
        nd = mesh.side_nodes(s)
        bc = problem.bc.side(s)
        assert isinstance(bc, Dirichlet)
        nodes.append(nd)
        vals.append(bc.g(x[nd], y[nd]))
    if not nodes:
        return np.zeros(0, int), np.zeros(0)
    nd, idx = np.unique(np.concatenate(nodes), return_index=True)
    return nd, np.concatenate(vals)[idx]


def primal_system(problem: Problem, mesh: Mesh2D, quad: Quadrature2D) -> LinearSystem:
    eps = problem.dielectric
    K = stiffness(mesh, quad, lambda X, Y: eps(X, Y))
    b = load(mesh, quad, problem.charge.density)
    dn, gv = dirichlet_data(problem, mesh)
    free = np.setdiff1d(np.arange(mesh.n_nodes), dn)
    KFF = K[free][:, free].tocsr()
    KFD = K[free][:, dn]
    lift = np.zeros(mesh.n_nodes)
    lift[dn] = gv
    P = sp.csr_matrix((np.ones(free.size), (free, np.arange(free.size))), shape=(mesh.n_nodes, free.size))
    const = float(b[dn] @ gv - gv @ (K[dn][:, dn] @ gv) / EIGHT_PI)
    return LinearSystem(KFF, FOUR_PI * b[free] - KFD @ gv, P, lift, "primal", const, +1)
