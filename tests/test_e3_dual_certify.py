"""E3: dual con función de corriente, certificación (C1a, C1c, C2a) y signos con fronteras mixtas."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from vsandwich.benchmark.adversary import nesterov
from vsandwich.benchmark.runner import build_systems, certified_direct
from vsandwich.fem.certify import bounds, cert_quadrature, gap_value
from vsandwich.fem.dual_stream import dual_system, flux_field
from vsandwich.fem.mesh2d import Mesh2D
from vsandwich.fem.primal import primal_system
from vsandwich.problems import cases
from vsandwich.problems.dielectrics import SmoothSlab
from vsandwich.quadrature.gauss import QuadBlock, build_quadrature, gauss_legendre_01

DATA = Path(__file__).parent / "data"
REF = json.loads((DATA / "pb_reference.json").read_text())["cases"]["5"]
L_REF, U_REF = REF["L"], REF["U"]


def _random_bounds(n: int, count: int, seed: int):
    p = cases.pb()
    m, sp_, sd = build_systems(p, n)
    cq = cert_quadrature(p, n)
    rng = np.random.default_rng(seed)
    for _ in range(count):
        amp = 10 ** rng.uniform(-3, 3, size=2)
        yield p, m, cq, sp_, sd, sp_.expand(amp[0] * rng.normal(size=sp_.n)), sd.expand(amp[1] * rng.normal(size=sd.n))


@pytest.mark.parametrize("n", [8, 16, 32])
def test_c1a_property_random_trials(n: int) -> None:
    viol = 0
    for p, m, cq, _, _, phi, psi in _random_bounds(n, 200 if n < 32 else 60, seed=n):
        B = bounds(p, m, cq, phi, psi)
        viol += (B.L - B.dq_L > U_REF) + (B.U + B.dq_U < L_REF)
    assert viol == 0


@pytest.mark.parametrize("n", [8, 16])
def test_c1a_adversarial_attack(n: int) -> None:
    p = cases.pb()
    m = Mesh2D(n)
    cq = cert_quadrature(p, n)
    sp12, sd12 = primal_system(p, m, cq.primary), dual_system(p, m, cq.primary)
    rng = np.random.default_rng(1)
    phi = sp12.expand(nesterov(sp12, rng.normal(size=sp12.n), 500))
    psi = sd12.expand(nesterov(sd12, rng.normal(size=sd12.n), 500))
    B = bounds(p, m, cq, phi, psi)
    assert B.L - B.dq_L <= U_REF and B.U + B.dq_U >= L_REF
    assert B.L <= L_REF and B.U >= U_REF  # a esta malla gruesa ni siquiera alcanza la referencia


def test_c1c_regression_against_v1() -> None:
    base = json.loads((DATA / "baseline_v1.json").read_text())["table_A3"]
    for row in base:
        B = certified_direct(cases.pb(), row["n"]).bounds
        assert abs(B.L - row["L"]) <= 1e-6 and abs(B.U - row["U"]) <= 1e-6


@pytest.mark.parametrize("make", [cases.pb, cases.s1b, lambda: cases.s2(0.37), cases.s3a, lambda: cases.s4(8.0)],
                         ids=["PB", "S1b", "S2-0.37", "S3a", "S4-c8"])
def test_c2a_gap_identity(make) -> None:
    p = make()
    n = 16
    s = certified_direct(p, n)
    cq = cert_quadrature(p, n)
    rng = np.random.default_rng(5)
    trials = [(s.phi, s.psi),
              (s.sys_p.expand(rng.normal(size=s.sys_p.n)), s.sys_d.expand(rng.normal(size=s.sys_d.n)))]
    for phi, psi in trials:
        B = bounds(p, s.mesh, cq, phi, psi)
        G = gap_value(p, s.mesh, cq.primary, phi, psi, exact_trace=B.dg_L != 0.0)
        assert abs(B.gap - G) <= 1e-10 * max(1.0, abs(B.U))
        assert B.L <= B.U


def test_s3a_signs_with_mixed_boundaries() -> None:
    """Placas Dirichlet, paredes Neumann: E* = -(V^2/8pi) int eps dx (campo uniforme exacto)."""
    p = cases.s3a(0.5)
    xs = gauss_legendre_01(400)
    E_star = -np.sum(xs.w * p.dielectric(xs.t, 0.5)) / (8 * np.pi)
    B = certified_direct(p, 32).bounds
    assert B.L == pytest.approx(E_star, abs=1e-12)  # phi = V y está en Q1
    assert B.U >= E_star - B.dq_U and B.U < 0
    # psi constante en cada pared; la 1.ª componente (derecha) fija el gauge. Flujo por la placa:
    # psi(0) - psi(1) = int D_y dx = -(V/d) int eps dx = 8 pi E*  (= -4 pi Q, Q = C V)
    s = certified_direct(p, 32)
    right, left = s.psi[s.mesh.side_nodes("right")], s.psi[s.mesh.side_nodes("left")]
    assert np.all(right == 0.0) and np.ptp(left) == 0.0
    assert left[0] - right[0] == pytest.approx(8 * np.pi * E_star, rel=2e-3)


def test_two_layers_aligned_gap_vanishes() -> None:
    B = certified_direct(cases.s2(0.5), 16).bounds
    assert B.gap <= 1e-10 and B.contains(cases.s2_exact(0.5))


def test_flux_of_Dh_through_random_rectangles() -> None:
    """oint D_h . n = 4 pi Q_dentro para psi_h ARBITRARIO (el rot de psi_h no aporta flujo)."""
    p, n = cases.pb(), 16
    m = Mesh2D(n)
    psi = np.random.default_rng(2).normal(size=m.n_nodes)
    rng, r = np.random.default_rng(3), gauss_legendre_01(20)
    q = build_quadrature(n, 12)
    for _ in range(20):
        x0, x1 = np.sort(rng.uniform(0.02, 0.98, 2))
        y0, y1 = np.sort(rng.uniform(0.02, 0.98, 2))
        flux = 0.0
        for (a, b, fixed, horiz, sgn) in ((x0, x1, y0, True, -1), (x0, x1, y1, True, 1),
                                          (y0, y1, x0, False, -1), (y0, y1, x1, False, 1)):
            cuts = np.unique(np.r_[a, np.arange(np.ceil(a * n), np.floor(b * n) + 1) / n, b])
            cuts = cuts[(cuts >= a) & (cuts <= b)]
            for c0, c1 in zip(cuts[:-1], cuts[1:]):
                t = c0 + (c1 - c0) * r.t
                X, Y = (t, np.full_like(t, fixed)) if horiz else (np.full_like(t, fixed), t)
                Xc, Yc = np.clip(X, 0, 1 - 1e-15), np.clip(Y, 0, 1 - 1e-15)
                i = np.minimum((np.mean(Xc) * n).astype(int), n - 1)
                j = np.minimum((np.mean(Yc) * n).astype(int), n - 1)
                blk = QuadBlock(np.array([i * n + j]), (X * n - i)[None], (Y * n - j)[None], r.w[None])
                dx, dy = flux_field(p, m, q, blk, psi)
                comp = dy if horiz else dx
                flux += sgn * float(np.sum(r.w * comp[0])) * (c1 - c0)
        rr = gauss_legendre_01(60)
        XX, YY = np.meshgrid(x0 + (x1 - x0) * rr.t, y0 + (y1 - y0) * rr.t, indexing="ij")
        Q = np.sum(np.outer(rr.w, rr.w) * p.charge.density(XX, YY)) * (x1 - x0) * (y1 - y0)
        assert flux == pytest.approx(4 * np.pi * Q, rel=1e-9, abs=1e-11)


def test_two_quadrature_orders_margin() -> None:
    """Casos suaves: delta_q <= 1e-3 (U - L)."""
    for n in (16, 32, 64):
        B = certified_direct(cases.pb(), n).bounds
        assert max(B.dq_L, B.dq_U) <= 1e-3 * B.gap
    B = certified_direct(cases.s1b(), 32).bounds
    assert max(B.dq_L, B.dq_U) <= 1e-3 * B.gap and B.contains(cases.W_S1)


def test_dirichlet_trace_correction_s4() -> None:
    """R2: con traza exacta la cota inferior es rigurosa para el dato g (no I_h g) y delta_g = O(h^2)."""
    dg = []
    for n in (16, 32):
        B = certified_direct(cases.s4(8.0), n).bounds
        assert B.dg_L != 0.0 and B.L <= B.U
        dg.append(abs(B.dg_L))
    assert 3.0 < dg[0] / dg[1] < 5.0
