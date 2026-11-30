"""E4: la maquinaria de medida de C3 (no los veredictos, que se registran en results/)."""
from __future__ import annotations

import numpy as np
import pytest

from vsandwich.benchmark import claims_fem as C
from vsandwich.benchmark.runner import certified_direct
from vsandwich.problems import cases


def test_cylinder_exact_field_interface_conditions() -> None:
    """phi continuo y D_n = eps d_r phi continuo en r = a (solución exacta del plano)."""
    c, a = 8.0, 0.2
    f = cases.CylinderField(c, a)
    th = np.linspace(0, 2 * np.pi, 17)
    xi, yi = 0.5 + a * (1 - 1e-7) * np.cos(th), 0.5 + a * (1 - 1e-7) * np.sin(th)
    xo, yo = 0.5 + a * (1 + 1e-7) * np.cos(th), 0.5 + a * (1 + 1e-7) * np.sin(th)
    np.testing.assert_allclose(f(xi, yi), f(xo, yo), atol=1e-7)
    Ein = f.E_inside
    gx, gy = f.grad_out(xo, yo)
    Dn_out = -(gx * np.cos(th) + gy * np.sin(th))
    Dn_in = c * Ein * np.cos(th)
    np.testing.assert_allclose(Dn_out, Dn_in, atol=1e-5)


def test_cylinder_energy_quadrature_converged() -> None:
    assert C.cylinder_energy(32.0, 400) == pytest.approx(C.cylinder_energy(32.0, 600), abs=1e-12)


def test_slab_force_three_ways_s3a() -> None:
    r = C.slab_force(cases.s3a, 0.5, 32)
    F = cases.s3a_force()
    assert r["F_hf"] == pytest.approx(F, rel=1e-6) and r["F_df"] == pytest.approx(F, rel=1e-6)


def test_aligned_dy_jump_and_trial_formula() -> None:
    s = certified_direct(cases.s2(0.5), 16)
    assert C.dy_jump(s.problem, s.mesh, s.phi, 0.5) <= 1e-10


def test_indicator_sums_to_gap_and_decomposes() -> None:
    v, d = C.c2c(16)
    s = certified_direct(cases.s1b(), 16)
    assert d["indicator"].sum() == pytest.approx(s.bounds.gap, abs=1e-15)
    assert d["error"].sum() == pytest.approx(cases.W_S1 - s.bounds.L, rel=1e-10)
