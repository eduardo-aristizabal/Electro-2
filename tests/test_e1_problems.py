"""E1: unidades, cargas (D_p), dieléctricos y cuadratura."""
from __future__ import annotations

import numpy as np
import pytest

from vsandwich import units
from vsandwich.problems import cases
from vsandwich.problems.boundary import BoundaryConditions, Dirichlet, Neumann
from vsandwich.problems.charges import (Gaussian2D, Gaussian3D, ManufacturedC10, ManufacturedS1b, SineCharge2D,
                                        SineCharge3D)
from vsandwich.problems.dielectrics import ProductSine, TwoLayer, Uniform
from vsandwich.problems.problem import Problem
from vsandwich.quadrature.cutcell import Circle
from vsandwich.quadrature.gauss import build_quadrature, gauss_legendre_01, integrate

H_CS = 1e-30  # paso complejo: derivada exacta a precisión de máquina
CHARGES_2D = [cases.PB_CHARGES, SineCharge2D(), ManufacturedS1b(), ManufacturedC10(), Gaussian2D(2.0, 0.5, 0.5, 0.03)]
CHARGES_3D = [cases.case_3d_b().charge, SineCharge3D()]


def _div2(ch, x, y):
    return (ch.particular_flux(x + 1j * H_CS, y + 0j)[0].imag + ch.particular_flux(x + 0j, y + 1j * H_CS)[1].imag) / H_CS


def _div3(ch, x, y, z):
    c = 1j * H_CS
    return (ch.particular_flux(x + c, y + 0j, z + 0j)[0].imag + ch.particular_flux(x + 0j, y + c, z + 0j)[1].imag
            + ch.particular_flux(x + 0j, y + 0j, z + c)[2].imag) / H_CS


@pytest.mark.parametrize("k", range(len(CHARGES_2D)))
def test_divergence_of_particular_flux_2d(k: int) -> None:
    ch = CHARGES_2D[k]
    rng = np.random.default_rng(10 + k)
    x, y = rng.uniform(0, 1, 200), rng.uniform(0, 1, 200)
    x, y = np.r_[x, 0.30, 0.30 + 1e-7], np.r_[y, 0.35, 0.35]  # incluye el centro de una gaussiana
    div, ref = _div2(ch, x, y), 4 * np.pi * ch.density(x, y)
    np.testing.assert_allclose(div, ref, rtol=1e-8, atol=1e-8 * np.abs(ref).max())


@pytest.mark.parametrize("k", range(len(CHARGES_3D)))
def test_divergence_of_particular_flux_3d(k: int) -> None:
    ch = CHARGES_3D[k]
    rng = np.random.default_rng(20 + k)
    p = rng.uniform(0, 1, (3, 200))
    p = np.c_[p, [0.3, 0.35, 0.4], [0.3 + 1e-5, 0.35, 0.4]]
    div, ref = _div3(ch, *p), 4 * np.pi * ch.density(*p)
    np.testing.assert_allclose(div, ref, rtol=1e-8, atol=1e-8 * np.abs(ref).max())


def test_flux_through_random_rectangles() -> None:
    """Gauss: oint D_p . n = 4 pi int_R rho en 20 rectángulos aleatorios (rtol 1e-9)."""
    ch, rng = cases.PB_CHARGES, np.random.default_rng(3)
    r = gauss_legendre_01(80)
    for _ in range(20):
        x0, x1 = np.sort(rng.uniform(-0.2, 1.2, 2))
        y0, y1 = np.sort(rng.uniform(-0.2, 1.2, 2))
        xs, ys = x0 + (x1 - x0) * r.t, y0 + (y1 - y0) * r.t
        flux = (np.sum(r.w * ch.particular_flux(x1 + 0 * ys, ys)[0]) - np.sum(r.w * ch.particular_flux(x0 + 0 * ys, ys)[0])) * (y1 - y0) \
            + (np.sum(r.w * ch.particular_flux(xs, y1 + 0 * xs)[1]) - np.sum(r.w * ch.particular_flux(xs, y0 + 0 * xs)[1])) * (x1 - x0)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        q = np.sum(np.outer(r.w, r.w) * ch.density(X, Y)) * (x1 - x0) * (y1 - y0)
        assert abs(flux - 4 * np.pi * q) <= 1e-9 * max(abs(4 * np.pi * q), 1e-3)


def test_total_charge() -> None:
    r = gauss_legendre_01(200)
    for ch, (a, b) in [(cases.PB_CHARGES, (-1.0, 2.0)), (SineCharge2D(), (0.0, 1.0)), (ManufacturedS1b(), (0.0, 1.0)),
                       (ManufacturedC10(), (0.0, 1.0))]:
        t = a + (b - a) * r.t
        X, Y = np.meshgrid(t, t, indexing="ij")
        assert np.sum(np.outer(r.w, r.w) * ch.density(X, Y)) * (b - a) ** 2 == pytest.approx(ch.total, rel=1e-12)
    t = -1 + 3 * r.t
    X, Y, Z = np.meshgrid(t, t, t, indexing="ij")
    W3 = np.einsum("i,j,k->ijk", r.w, r.w, r.w)
    ch3 = cases.case_3d_b().charge
    assert np.sum(W3 * ch3.density(X, Y, Z)) * 27 == pytest.approx(ch3.total, rel=1e-12)


def test_gaussian3d_small_r_branch_is_continuous() -> None:
    g = Gaussian3D(1.0, 0.0, 0.0, 0.0, 0.1)
    for r in (1e-9, 9.9e-5, 1.01e-4, 1e-3):
        assert g.particular_flux(np.array(r), np.array(0.0), np.array(0.0))[0] == pytest.approx(
            np.array(_reference_3d(r, 0.1)), rel=1e-9)


def _reference_3d(r: float, s: float) -> float:
    from mpmath import mp, erf, exp, sqrt, pi
    mp.dps = 40
    u = mp.mpf(r) / s
    return float((erf(u / sqrt(2)) - sqrt(2 / pi) * u * exp(-u * u / 2)) / mp.mpf(r) ** 2)


def test_cutcell_disk_area() -> None:
    circ = Circle(0.5, 0.5, 0.2)
    q = build_quadrature(64, 12, circ, level=6)
    area = integrate(q, lambda x, y: ((x - 0.5) ** 2 + (y - 0.5) ** 2 < 0.04).astype(float))
    assert abs(area - np.pi * 0.04) <= 1e-6


def test_straight_interface_split_is_exact() -> None:
    for a in (0.5, 0.37):
        q = build_quadrature(16, 6, TwoLayer(1.0, 4.0, a).interface())
        assert integrate(q, lambda x, y: TwoLayer(1.0, 4.0, a)(x, y)) == pytest.approx(a + 4 * (1 - a), abs=1e-14)


def test_independent_quadrature_objects() -> None:
    q1, q2 = build_quadrature(8, 6), build_quadrature(8, 6)
    assert not np.shares_memory(q1.blocks[0].s, q2.blocks[0].s)


def test_stratified_unbiased() -> None:
    import jax
    from vsandwich.quadrature.stratified import stratified_2d
    ch = cases.PB_CHARGES
    exact = integrate(build_quadrature(32, 12), ch.density)
    est = [float(np.sum(np.asarray(p.w) * ch.density(np.asarray(p.x), np.asarray(p.y))))
           for p in (stratified_2d(jax.random.PRNGKey(k), 24) for k in range(40))]
    assert abs(np.mean(est) - exact) < 4 * np.std(est, ddof=1) / np.sqrt(40)


def test_units_coulomb_law() -> None:
    """1 statC a 1 cm de 1 statC ejerce 1 dyn: q^2 / (4 pi eps0 r^2) en SI = 1e-5 N."""
    F = units.STATCOULOMB_IN_C**2 / (4 * np.pi * units.EPS0_SI * 0.01**2)
    assert F == pytest.approx(units.DYNE_IN_N, rel=1e-9)
    # 1 statV = 1 erg / 1 statC
    assert units.ERG_IN_J / units.STATCOULOMB_IN_C == pytest.approx(units.STATVOLT_IN_V, rel=1e-12)
    # capacitancia 1 cm: C = 4 pi eps0 * (1 cm) (esfera de radio 1 cm)
    assert units.CM_CAPACITANCE_IN_F == pytest.approx(4 * np.pi * units.EPS0_SI * 0.01, rel=1e-9)
    assert units.CM_CAPACITANCE_IN_F == pytest.approx(1.11265e-12, rel=1e-5)
    assert units.STATCOULOMB_IN_C == pytest.approx(3.33564e-10, rel=1e-5)


def test_neumann_requires_zero_normal_flux() -> None:
    bc = BoundaryConditions(bottom=Dirichlet(), right=Neumann(), top=Dirichlet(), left=Neumann())
    with pytest.raises(ValueError):
        Problem(Uniform(), SineCharge2D(), bc)  # D_p,x != 0 en x = 1
    assert cases.s2().bc.neumann_components() == (("right",), ("left",))
    assert BoundaryConditions(Neumann(), Neumann(), Dirichlet(), Neumann()).neumann_components() == (("left", "bottom", "right"),)


def test_eps_positive() -> None:
    x, y = np.meshgrid(np.linspace(0, 1, 101), np.linspace(0, 1, 101))
    for d in (ProductSine(0.5, True), ProductSine(0.2, False), cases.pb().dielectric, cases.s3b().dielectric):
        assert d(x, y).min() > 0
