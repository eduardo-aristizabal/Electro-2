"""E8: Nédélec en hexaedros: div(rot N) = 0, continuidad tangencial, rot(grad) = 0, gauge, sándwich 3D."""
from __future__ import annotations

import numpy as np
import pytest

from vsandwich.fem.dual_vector import dual_operator, gap_value_3d, solve_dual_3d, upper_value_3d
from vsandwich.fem.mesh3d import Mesh3D, lower_value_3d, primal_system_3d, quad3d
from vsandwich.fem.nedelec3d import EdgeSpace, nedelec_values
from vsandwich.problems import cases
from vsandwich.solvers.direct import solve_direct

H = 1e-30


def test_divergence_of_curl_basis_vanishes() -> None:
    rng = np.random.default_rng(0)
    s, t, u = rng.uniform(0, 1, (3, 20))
    h = 0.25
    div = np.zeros((20, 12))
    for ax, (ds, dt, du) in enumerate(((1, 0, 0), (0, 1, 0), (0, 0, 1))):
        _, C = nedelec_values(s + 1j * H * ds, t + 1j * H * dt, u + 1j * H * du, h)
        div += C[:, :, ax].imag / H / h
    assert np.abs(div).max() < 1e-12
    # control: el paso complejo SÍ detecta derivadas no nulas (los valores de N dependen de s, t, u)
    V, _ = nedelec_values(s, t + 1j * H, u, h)
    assert np.abs(V[:, 0, 0].imag).max() > 0


def test_tangential_continuity_between_neighbours() -> None:
    m = Mesh3D(3)
    E = EdgeSpace(m)
    a = np.random.default_rng(1).normal(size=E.n_edges)
    r = np.random.default_rng(2).uniform(0, 1, (2, 10))
    e = lambda i, j, k: (i * m.n + j) * m.n + k  # noqa: E731
    for axis, (e1, e2) in enumerate(((e(0, 1, 1), e(1, 1, 1)), (e(1, 0, 1), e(1, 1, 1)), (e(1, 1, 0), e(1, 1, 1)))):
        ref1, ref2 = [None] * 3, [None] * 3
        others = [d for d in range(3) if d != axis]
        for ref, side in ((ref1, 1.0), (ref2, 0.0)):
            ref[axis] = np.full(10, side)
            ref[others[0]], ref[others[1]] = r
        v1, _ = nedelec_values(*ref1, m.h)
        v2, _ = nedelec_values(*ref2, m.h)
        A1 = np.einsum("a,pai->pi", a[E.conn[e1]], v1)
        A2 = np.einsum("a,pai->pi", a[E.conn[e2]], v2)
        np.testing.assert_allclose(A1[:, others], A2[:, others], atol=1e-12)


def test_curl_kills_discrete_gradients_and_load_is_orthogonal() -> None:
    m = Mesh3D(4)
    K, g, _ = dual_operator(cases.case_3d_b(), m, quad3d(4))
    G = EdgeSpace(m).gradient_matrix()
    v = np.random.default_rng(3).normal(size=m.n_nodes)
    assert np.abs(K @ (G @ v)).max() < 1e-10 * np.abs(K).max()
    assert abs(g @ (G @ v)) < 1e-10 * np.linalg.norm(g) * np.linalg.norm(G @ v)
    assert EdgeSpace(m).comb_tree().size == m.n_nodes - 1


def test_gauge_invariance_and_gap_identity() -> None:
    p, m, q = cases.case_3d_b(), Mesh3D(6), quad3d(4)
    a1, a2 = solve_dual_3d(p, m, q, "tree"), solve_dual_3d(p, m, q, "singular")
    assert np.linalg.norm(a1 - a2) > 1e-3 * np.linalg.norm(a1)          # gauges distintos
    q8 = quad3d(8)
    assert upper_value_3d(p, m, q8, a1)[0] == pytest.approx(upper_value_3d(p, m, q8, a2)[0], rel=1e-8)
    phi = solve_direct(primal_system_3d(p, m, q))
    L, U = lower_value_3d(p, m, q8, phi)[0], upper_value_3d(p, m, q8, a1)[0]
    assert U - L == pytest.approx(gap_value_3d(p, m, q8, phi, a1), rel=1e-10)


def test_3d_a_bracket() -> None:
    p, m, q = cases.case_3d_a(), Mesh3D(6), quad3d(4)
    phi, a = solve_direct(primal_system_3d(p, m, q)), solve_dual_3d(p, m, q)
    assert lower_value_3d(p, m, quad3d(8), phi)[0] <= cases.W_3DA <= upper_value_3d(p, m, quad3d(8), a)[0]
