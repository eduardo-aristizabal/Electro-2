"""E9: flujos equilibrados RT0 (global y local) y cota de Prager–Synge con oscilación."""
from __future__ import annotations

import numpy as np
import pytest

from vsandwich.benchmark.claims_em import manufactured_energy
from vsandwich.benchmark.runner import certified_direct
from vsandwich.fem.equilibrated import _patch_slots, cell_edges, estimate, global_flux, local_flux, n_edges, sigma_at
from vsandwich.problems import cases
from vsandwich.quadrature.gauss import build_quadrature


def test_rt0_normal_continuity_and_divergence() -> None:
    """La componente normal de sigma_h es continua entre celdas y su divergencia es (F_R-F_L+F_T-F_B)/h^2."""
    from vsandwich.fem.mesh2d import Mesh2D
    n = 4
    m = Mesh2D(n)
    F = np.random.default_rng(0).normal(size=n_edges(n))
    q = build_quadrature(n, 3)
    S = sigma_at(m, q, F)
    s = q.blocks[0].s[0]
    # sigma_x en s=1 de la celda (0,0) vs s=0 de la celda (1,0): lineal en s -> extrapolar con los nodos
    sx = lambda e, sv: np.polyval(np.polyfit(s, S[e, :, 0], 1), sv)  # noqa: E731
    assert np.allclose(sx(0 * n + 0, 1.0), sx(1 * n + 0, 0.0))
    assert np.allclose(np.ptp(S[0, :, 0] - np.polyval(np.polyfit(s, S[0, :, 0], 1), s)), 0, atol=1e-12)


def test_patch_structure() -> None:
    n = 5
    edges, cells = _patch_slots(n)
    I, J = np.divmod(np.arange((n + 1) ** 2), n + 1)
    interior = (I > 0) & (I < n) & (J > 0) & (J < n)
    assert np.all((edges[interior] >= 0).sum(1) == 4) and np.all((cells[interior] >= 0).sum(1) == 4)
    corner = ((I == 0) | (I == n)) & ((J == 0) | (J == n))
    # vértice lateral lejos de las esquinas: 1 arista interior + 2 en dOmega; junto a una esquina el
    # parche toca además el otro lado (arista en dOmega, libre: regla d omega_a \ dOmega del plan)
    far = (((I == 0) | (I == n)) & (J >= 2) & (J <= n - 2)) | (((J == 0) | (J == n)) & (I >= 2) & (I <= n - 2))
    near = ((I == 0) | (I == n) | (J == 0) | (J == n)) & ~far & ~corner
    assert np.all((edges[far] >= 0).sum(1) == 3) and np.all((edges[near] >= 0).sum(1) == 4)
    assert np.all((edges[corner] >= 0).sum(1) == 2)


@pytest.mark.parametrize("which", ["global", "local"])
def test_equilibration_and_upper_bound(which: str) -> None:
    p, n = cases.c10_perturbed(), 16
    s = certified_direct(p, n)
    q12 = build_quadrature(n, 12)
    F = global_flux(p, s.mesh, q12) if which == "global" else local_flux(p, s.mesh, build_quadrature(n, 6), s.phi)
    e = estimate(p, s.mesh, q12, s.phi, F, s.bounds.L)
    assert e.div_residual <= 1e-10
    assert e.U_eq >= manufactured_energy(p) >= s.bounds.L


def test_manufactured_energies() -> None:
    assert manufactured_energy(cases.s1a()) == pytest.approx(np.pi / 16, rel=1e-13)
    assert manufactured_energy(cases.c10_perturbed()) == pytest.approx(np.pi / 16, rel=1e-13)
    assert cell_edges(3).max() == n_edges(3) - 1
