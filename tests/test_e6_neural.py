"""E6: ansätze neuronales (vínculo exacto, frontera dura, identidad de la brecha, insesgadez)."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vsandwich.neural import functionals as F
from vsandwich.neural.models import init_mlp, phi_net
from vsandwich.problems import cases
from vsandwich.quadrature.stratified import PointSet, gauss_legendre_grid, stratified_2d

P = cases.pb()


def _params(seed: int):
    return init_mlp(jax.random.PRNGKey(seed), 24, 2)


def test_divergence_constraint_for_any_psi() -> None:
    p = _params(3)

    def D(xy):
        pts = PointSet(xy[None, 0], xy[None, 1], jnp.ones(1))
        dx, dy = F.flux(p, P, pts)
        return jnp.stack([dx[0], dy[0]])

    for xy in ((0.3, 0.4), (0.7, 0.2), (0.55, 0.9), (0.30, 0.35)):
        J = jax.jacfwd(D)(jnp.array(xy))
        assert float(J[0, 0] + J[1, 1]) == pytest.approx(float(4 * np.pi * P.charge.density(*xy)), rel=1e-8, abs=1e-9)


def test_phi_vanishes_on_boundary() -> None:
    p = _params(1)
    X = jnp.array([[0.0, 0.3], [1.0, 0.7], [0.4, 0.0], [0.6, 1.0]])
    assert float(jnp.max(jnp.abs(phi_net(p, X)))) < 1e-14


@pytest.mark.parametrize("s", range(3))
def test_gap_identity_random_networks(s: int) -> None:
    q = gauss_legendre_grid(64)
    pp, ps = _params(10 + s), _params(20 + s)
    L, U, G = F.lower(pp, P, q), F.upper(ps, P, q), F.gap(pp, ps, P, q)
    assert float(U - L) == pytest.approx(float(G), rel=1e-10)


def test_stratified_upper_is_unbiased() -> None:
    ps = _params(4)
    exact = float(F.upper(ps, P, gauss_legendre_grid(240)))
    est = np.array([float(F.upper(ps, P, stratified_2d(jax.random.PRNGKey(k), 32))) for k in range(40)])
    assert abs(est.mean() - exact) < 4 * est.std(ddof=1) / np.sqrt(est.size)


def test_same_particular_flux_as_fem() -> None:
    """Una sola implementación de D_p: NumPy y jax.numpy dan lo mismo."""
    x, y = np.linspace(0, 1, 7), np.linspace(1, 0, 7)
    a = P.charge.particular_flux(x, y)
    b = P.charge.particular_flux(jnp.asarray(x), jnp.asarray(y), jnp)
    np.testing.assert_allclose(a[0], np.asarray(b[0]), rtol=1e-14)
