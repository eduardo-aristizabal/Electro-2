"""E5: solvers propios (C4f), monotonía de las cotas por iteración y determinismo."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse.linalg as spla

from vsandwich.benchmark.runner import build_systems
from vsandwich.fem.certify import cert_quadrature, certify
from vsandwich.problems import cases
from vsandwich.solvers.annealing import Annealing
from vsandwich.solvers.base import Budget
from vsandwich.solvers.cg import CG
from vsandwich.solvers.direct import Direct
from vsandwich.solvers.precond import ilu, jacobi
from vsandwich.solvers.stationary import GaussSeidel, greedy_coloring


@pytest.fixture(scope="module")
def pb32():
    return build_systems(cases.pb(), 32)


@pytest.mark.parametrize("kind", ["primal", "dual"])
def test_c4f_cg_matches_scipy_and_direct(pb32, kind: str) -> None:
    s = pb32[1] if kind == "primal" else pb32[2]
    x_ref = Direct().solve(s).final
    tr = CG().solve(s, np.zeros(s.n), Budget(rtol=1e-10))
    count = [0]
    x_sp, info = spla.cg(s.K, s.rhs, rtol=1e-10, maxiter=10_000, callback=lambda _: count.__setitem__(0, count[0] + 1))
    assert info == 0 and tr.converged
    assert np.linalg.norm(tr.final - x_ref) / np.linalg.norm(x_ref) <= 1e-7
    assert np.linalg.norm(tr.final - x_sp) / np.linalg.norm(x_sp) <= 1e-7
    assert abs(int(tr.iters[-1]) - count[0]) <= 2


@pytest.mark.parametrize("pre", ["none", "jacobi", "ilu"])
def test_bounds_monotone_along_cg(pb32, pre: str) -> None:
    m, sp_, sd = pb32
    mk = {"none": lambda K: None, "jacobi": jacobi, "ilu": ilu}[pre]
    tp = CG(mk(sp_.K)).solve(sp_, np.zeros(sp_.n), Budget(rtol=1e-10))
    td = CG(mk(sd.K)).solve(sd, np.zeros(sd.n), Budget(rtol=1e-10))
    assert np.all(np.diff(tp.objective) >= -1e-12)   # L_k no decreciente
    assert np.all(np.diff(td.objective) <= 1e-12)    # U_k no creciente
    # certificación independiente sobre iterados submuestreados: siempre válida
    p = cases.pb()
    sub = lambda t: type(t)(t.iterates[::8], t.iters[::8], t.matvecs[::8], t.seconds[::8], t.residuals[::8],  # noqa: E731
                            t.objective[::8], t.converged)
    for B in certify(p, m, cert_quadrature(p, 32), sp_, sub(tp), sd, sub(td)):
        assert B.L - B.dq_L <= B.U + B.dq_U


def test_gauss_seidel_converges_and_coloring_is_proper(pb32) -> None:
    s = pb32[1]
    col = greedy_coloring(s.K)
    rows, cols = s.K.nonzero()
    off = rows != cols
    assert np.all(col[rows[off]] != col[cols[off]]) and col.max() + 1 <= 9
    tr = GaussSeidel().solve(s, np.zeros(s.n), Budget(max_iters=20_000, rtol=1e-8))
    assert tr.converged
    assert np.linalg.norm(tr.final - Direct().solve(s).final) <= 1e-6 * np.linalg.norm(Direct().solve(s).final)


def test_annealing_deterministic_with_seed(pb32) -> None:
    s = pb32[1]
    a = Annealing(seed=3, phi_scale=1.0).solve(s, np.zeros(s.n), Budget(max_iters=30))
    b = Annealing(seed=3, phi_scale=1.0).solve(s, np.zeros(s.n), Budget(max_iters=30))
    c = Annealing(seed=4, phi_scale=1.0).solve(s, np.zeros(s.n), Budget(max_iters=30))
    assert np.array_equal(a.final, b.final) and not np.array_equal(a.final, c.final)


def test_energy_from_residual_along_trace(pb32) -> None:
    s = pb32[2]
    tr = CG().solve(s, np.zeros(s.n), Budget(max_iters=40, record_every=5))
    for x, J in zip(tr.iterates, tr.objective):
        assert J == pytest.approx(s.value(x), rel=1e-11, abs=1e-13)
