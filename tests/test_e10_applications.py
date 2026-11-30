"""E10: maquinaria de las aplicaciones C12–C14 (no los veredictos, que se registran en results/apps.json)."""
from __future__ import annotations

import numpy as np
import pytest

from helpers import solve_primal
from vsandwich import theory as T
from vsandwich.benchmark.runner import certified_direct
from vsandwich.fem.certify import lower_value
from vsandwich.fem.forces import charge_force
from vsandwich.problems import cases
from vsandwich.problems.charges import Gaussian2D
from vsandwich.problems.dielectrics import Uniform
from vsandwich.problems.problem import Problem
from vsandwich.quadrature.cutcell import Circle, Circles
from vsandwich.quadrature.gauss import build_quadrature, integrate


def test_wiener_contains_fem_interval() -> None:
    r"""Teorema: $\varphi=Vy$ y $\mathbf D=D_0\hat y$ están en los espacios discretos, luego Wiener ⊇ [eps_lo, eps_hi]."""
    for p, f2 in ((cases.checkerboard(2, 10.0), 0.5), (cases.disk_array(0.4, 10.0), 0.4)):
        B = certified_direct(p, 16).bounds
        lo, hi = cases.eps_eff_interval(B.L, B.U)
        w_lo, w_hi = T.wiener(1.0, 10.0, f2)
        tol = 8 * np.pi * max(B.dq_L, B.dq_U) + (1e-3 if p.name.startswith("discos") else 0.0)  # área discreta de los discos
        assert w_lo - tol <= lo <= hi <= w_hi + tol


def test_piecewise_constant_per_element_when_aligned() -> None:
    for p, n in ((cases.checkerboard(4, 7.0), 16), (cases.square_inclusion(5.0), 12)):
        q = build_quadrature(n, 6)
        X, Y = q.points(q.blocks[0])
        e = p.dielectric(X, Y)
        assert np.all(e.max(axis=1) == e.min(axis=1))


def test_circles_matches_circle_and_area() -> None:
    rng = np.random.default_rng(0)
    x0, y0 = rng.random(200), rng.random(200)
    x1, y1 = x0 + 0.05, y0 + 0.05
    np.testing.assert_array_equal(Circles(((0.4, 0.6),), 0.2).cuts(x0, x1, y0, y1), Circle(0.4, 0.6, 0.2).cuts(x0, x1, y0, y1))
    p = cases.disk_array(0.35, 10.0)
    q = build_quadrature(64, 4, p.dielectric.interface(), level=6)
    assert integrate(q, lambda x, y: (p.dielectric(x, y) > 1.0).astype(float)) == pytest.approx(0.35, abs=2e-4)


def test_singularity_exponents() -> None:
    for c in (2.0, 4.0, 16.0, 100.0):
        lam = T.lambda_corner(c)
        assert abs(c * np.tan(lam * np.pi / 4) + np.tan(3 * lam * np.pi / 4)) < 1e-8
    lams = [T.lambda_corner(c) for c in (1.0, 2.0, 10.0, 1e3, 1e8)]
    assert lams[0] == 1.0 and np.all(np.diff(lams) < 0) and lams[-1] == pytest.approx(2 / 3, abs=1e-6)
    assert T.lambda_checkerboard(1.0) == pytest.approx(1.0)
    assert T.lambda_checkerboard(10.0) == T.lambda_checkerboard(0.1)


def test_hs_bounds_ordering_and_mg() -> None:
    f = np.linspace(0, 1, 11)
    w_lo, w_hi = T.wiener(1.0, 10.0, f)
    h_lo, h_hi = T.hashin_shtrikman_2d(1.0, 10.0, f)
    assert np.all(w_lo <= h_lo + 1e-12) and np.all(h_lo <= h_hi + 1e-12) and np.all(h_hi <= w_hi + 1e-12)
    np.testing.assert_allclose(h_lo, T.maxwell_garnett_2d(1.0, 10.0, f), rtol=1e-12)


def test_charge_force_matches_finite_difference_of_L() -> None:
    r"""$F_y=\int\rho E_y$ frente a $-\partial_{y_0}L_h$ por diferencia centrada (Hellmann–Feynman discreto)."""
    n, d, delta, s = 32, 0.15, 1e-3, 0.05

    def L(dd: float) -> float:
        p = cases.image_charge(4.0, dd, "vacuum", sigma=s)
        m, phi = solve_primal(p, n)
        return lower_value(p, m, build_quadrature(n, 12, p.dielectric.interface(), 6), phi)

    p = cases.image_charge(4.0, d, "vacuum", sigma=s)
    m, phi = solve_primal(p, n)
    _, fy = charge_force(m, build_quadrature(n, 12, p.dielectric.interface(), 6), phi, p.charge)
    fd = -(L(d + delta) - L(d - delta)) / (2 * delta)
    assert fy == pytest.approx(fd, rel=2e-3)


def test_charge_force_uniform_scaling() -> None:
    r"""En un medio uniforme, $\varphi_h\propto1/\varepsilon$: $F(\varepsilon)=F(1)/\varepsilon$ exactamente."""
    q = Gaussian2D(1.0, 0.5, 0.62, 0.04)
    n = 24
    quad = build_quadrature(n, 8)
    forces = []
    for eps in (1.0, 4.0):
        p = Problem(Uniform(eps), q)
        m, phi = solve_primal(p, n)
        forces.append(charge_force(m, quad, phi, q)[1])
    assert forces[1] == pytest.approx(forces[0] / 4.0, rel=1e-10)
