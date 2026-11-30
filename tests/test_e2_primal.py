"""E2: FEM primal Q1 con fronteras generales."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse.linalg as spla

from helpers import certified_L, loglog_slope, solve_primal
from vsandwich.fem.assemble2d import mass, stiffness
from vsandwich.fem.mesh2d import Mesh2D
from vsandwich.fem.primal import primal_system
from vsandwich.problems import cases
from vsandwich.problems.charges import ScaledCharge
from vsandwich.problems.dielectrics import Scaled
from vsandwich.problems.problem import Problem
from vsandwich.quadrature.gauss import build_quadrature
from vsandwich.solvers.base import LinearSystem

NS = (8, 16, 32, 64)


def test_spd_and_smallest_eigenvalue() -> None:
    n = 24
    m, q = Mesh2D(n), build_quadrature(n, 6)
    s: LinearSystem = primal_system(cases.s1a(), m, q)
    K = s.K
    assert abs(K - K.T).max() < 1e-12
    free = s.prolong.nonzero()[0]
    M = mass(m, q)[free][:, free]
    lam = spla.eigsh(K.tocsc(), k=1, M=M.tocsc(), sigma=0, which="LM")[0][0]
    assert lam > 0  # SPD
    assert abs(lam - 2 * np.pi**2) / (2 * np.pi**2) <= (np.pi / n) ** 2 / 6


@pytest.mark.parametrize("make", [cases.s1a, cases.s1b], ids=["S1a", "S1b"])
def test_manufactured_order_two(make) -> None:
    errs, gaps = [], []
    for n in NS:
        m, phi = solve_primal(make(), n)
        x, y = m.xy
        errs.append(np.abs(phi - cases.exact_s1(x, y)).max())
        gaps.append(cases.W_S1 - certified_L(make(), n))
    h = 1.0 / np.array(NS)
    assert loglog_slope(h, errs).within(1.8, 2.2)
    assert loglog_slope(h, gaps).within(1.8, 2.2)
    assert min(gaps) > 0  # cota inferior


@pytest.mark.parametrize("lam", [0.3, 7.0])
def test_scale_invariances(lam: float) -> None:
    base = cases.pb()
    W = certified_L(base, 16)
    rho_scaled = Problem(base.dielectric, ScaledCharge(base.charge, lam))
    eps_scaled = Problem(Scaled(base.dielectric, lam), base.charge)
    assert certified_L(rho_scaled, 16) == pytest.approx(lam**2 * W, rel=1e-10)
    assert certified_L(eps_scaled, 16) == pytest.approx(W / lam, rel=1e-10)


def test_two_layers_aligned_exact() -> None:
    assert certified_L(cases.s2(0.5), 16) == pytest.approx(cases.s2_exact(0.5), abs=1e-10)
    # interfaz no alineada: cota inferior estricta
    assert certified_L(cases.s2(0.37), 16) < cases.s2_exact(0.37)


def test_energy_from_residual_matches_quadratic() -> None:
    p = cases.s4(8.0)
    m = Mesh2D(16)
    s = primal_system(p, m, build_quadrature(16, 6, p.dielectric.interface(), 3))
    x = np.random.default_rng(0).normal(size=s.n)
    assert s.value(x) == pytest.approx(s.value_from_residual(x, s.rhs - s.K @ x), rel=1e-12)


def test_stiffness_annihilates_constants() -> None:
    m = Mesh2D(10)
    K = stiffness(m, build_quadrature(10, 6), lambda x, y: cases.pb().dielectric(x, y))
    assert np.abs(K @ np.ones(m.n_nodes)).max() < 1e-12
