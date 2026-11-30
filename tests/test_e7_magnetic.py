"""E7: dualidad magnética (C8′): extremos invertidos e isomorfismo con el problema eléctrico."""
from __future__ import annotations

import numpy as np
import pytest

from vsandwich.fem.certify import cert_quadrature
from vsandwich.magnetostatics import MagneticProblem, emag_A, emag_B, magnetic_bounds, magnetic_gap
from vsandwich.problems import cases
from vsandwich.problems.dielectrics import SmoothDisk

MP = MagneticProblem(cases.magnetic_current())


def test_isomorphism_and_gap_identity() -> None:
    mb = magnetic_bounds(MP, 32)
    B = mb.solved.bounds
    assert mb.E_A == pytest.approx(-B.L, abs=1e-12) and mb.E_B == pytest.approx(-B.U, abs=1e-12)
    assert (mb.E_A - mb.E_B) == pytest.approx(mb.gap_identity, abs=1e-10)


def test_extrema_are_inverted_for_random_trials() -> None:
    """E[A] es MÍNIMO (cualquier A_h lo sube) y E[B] es MÁXIMO (cualquier B_h admisible lo baja)."""
    mb = magnetic_bounds(MP, 16)
    s = mb.solved
    q = cert_quadrature(s.problem, 16).primary
    rng = np.random.default_rng(0)
    for _ in range(20):
        dA = s.sys_p.prolong @ (1e-2 * rng.normal(size=s.sys_p.n))
        dpsi = s.sys_d.prolong @ (1e-2 * rng.normal(size=s.sys_d.n))
        assert emag_A(MP, s.mesh, q, s.phi + dA) >= mb.E_A - 1e-14
        assert emag_B(MP, s.mesh, q, s.psi + dpsi) <= mb.E_B + 1e-14
    assert -mb.E_A <= -mb.E_B  # W_lower <= W_upper


def test_permeability_extension() -> None:
    mp = MagneticProblem(cases.magnetic_current(), mu=SmoothDisk(eps_in=3.0))
    mb = magnetic_bounds(mp, 32)
    assert mb.W_lower <= mb.W_upper
    assert (mb.E_A - mb.E_B) == pytest.approx(mb.gap_identity, abs=1e-10)
    s = mb.solved
    q = cert_quadrature(s.problem, 32).primary
    assert magnetic_gap(mp, s.mesh, q, s.phi, s.psi) == pytest.approx(s.bounds.gap, abs=1e-12)
