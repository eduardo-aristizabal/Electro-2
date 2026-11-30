# Código del proyecto `vsandwich` (bundle reconstruible)

**Versión:** 1.0 · **Fecha:** 2026-11-10 · Copia local transcrita del Project para el paso E0.

## Archivos

### FILE: README.md
````markdown
# vsandwich: sándwich variacional con redes neuronales (prototipo)

Ver el README original en el Project (vsandwich_codigo.md v1.0).
````

### FILE: run_experiment.py
````python
"""Experimento: sándwich variacional con redes neuronales.

    python run_experiment.py --steps 6000 --width 64 --depth 3 --seed 0 --out results.json
"""
from __future__ import annotations

import argparse
import json
import time

import jax

import vsandwich  # noqa: F401  (activa float64)
from vsandwich.functionals import gap_residual, lower_bound, upper_bound
from vsandwich.models import init_mlp
from vsandwich.problems import Problem
from vsandwich.quadrature import gauss_legendre_2d, stratified_2d
from vsandwich.reference import reference_energy
from vsandwich.training import fit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--nq-train", type=int, default=64)
    ap.add_argument("--nq-eval", type=int, default=160)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eps-max", type=float, default=5.0)
    ap.add_argument("--out", type=str, default="results.json")
    a = ap.parse_args()

    prob = Problem(eps_max=a.eps_max)
    q_ev = gauss_legendre_2d(a.nq_eval)
    k1, k2 = jax.random.split(jax.random.PRNGKey(a.seed))
    sizes = [2] + [a.width] * a.depth + [1]

    t0 = time.time()
    p_phi, h_phi = fit(lambda p, k: -lower_bound(p, prob, stratified_2d(k, a.nq_train)), init_mlp(k1, sizes), a.steps, a.lr, tag="phi", seed=a.seed)
    p_psi, h_psi = fit(lambda p, k: upper_bound(p, prob, stratified_2d(k, a.nq_train)), init_mlp(k2, sizes), a.steps, a.lr, tag="psi", seed=a.seed + 1)

    L = float(lower_bound(p_phi, prob, q_ev))
    U = float(upper_bound(p_psi, prob, q_ev))
    G = float(gap_residual(p_phi, p_psi, prob, q_ev))
    refs = {n: reference_energy(prob, n) for n in (64, 128, 256)}
    out = dict(
        L=L, U=U, gap=U - L, gap_identity_residual=G, gap_identity_error=abs((U - L) - G),
        rel_gap=(U - L) / (0.5 * (U + L)), W_ref_fd=refs, seconds=time.time() - t0, args=vars(a),
        hist_phi=h_phi, hist_psi=h_psi,
    )
    print(json.dumps({k: v for k, v in out.items() if not k.startswith("hist")}, indent=2))
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
````

### FILE: results.json
````json
{
  "L": 0.6661742442056963,
  "U": 0.6664976065711795,
  "gap": 0.0003233623654832485,
  "gap_identity_residual": 0.0003233623654815216,
  "gap_identity_error": 1.7268630102262872e-15,
  "rel_gap": 0.000485284303551164,
  "W_ref_fd": {"64": 0.6669215544640769, "128": 0.6664027615918352, "256": 0.6662708762507175},
  "seconds": 205.031973361969
}
````

### FILE: vsandwich/__init__.py
````python
import jax

jax.config.update("jax_enable_x64", True)  # las cotas exigen cuadratura/precisión doble
````

### FILE: vsandwich/problems.py
````python
"""Problema de electrostática 2D con dieléctrico suave y carga libre."""
from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
from jax import Array
from jax.scipy.special import erf

FOUR_PI = 4.0 * jnp.pi
SQRT2 = jnp.sqrt(2.0)


@dataclass(frozen=True)
class Problem:
    charges: tuple[tuple[float, float, float, float], ...] = (
        (1.0, 0.30, 0.35, 0.08),
        (-0.7, 0.65, 0.60, 0.08),
    )
    eps_max: float = 5.0
    disk: tuple[float, float, float, float] = (0.5, 0.5, 0.22, 0.04)

    def eps(self, x: Array, y: Array) -> Array:
        xc, yc, r0, w = self.disk
        r = jnp.sqrt((x - xc) ** 2 + (y - yc) ** 2)
        inside = 0.5 * (1.0 - jnp.tanh((r - r0) / w))
        return 1.0 + (self.eps_max - 1.0) * inside

    def rho(self, x: Array, y: Array) -> Array:
        out = jnp.zeros_like(x * y)
        for q, x0, y0, s in self.charges:
            gx = jnp.exp(-0.5 * ((x - x0) / s) ** 2) / (jnp.sqrt(2 * jnp.pi) * s)
            gy = jnp.exp(-0.5 * ((y - y0) / s) ** 2) / (jnp.sqrt(2 * jnp.pi) * s)
            out = out + q * gx * gy
        return out

    def cum_rho_x(self, x: Array, y: Array) -> Array:
        """R(x, y) = int_0^x rho(s, y) ds, exacta."""
        out = jnp.zeros_like(x * y)
        for q, x0, y0, s in self.charges:
            gy = jnp.exp(-0.5 * ((y - y0) / s) ** 2) / (jnp.sqrt(2 * jnp.pi) * s)
            gx_int = 0.5 * (erf((x - x0) / (SQRT2 * s)) - erf((0.0 - x0) / (SQRT2 * s)))
            out = out + q * gx_int * gy
        return out

    def particular_flux(self, x: Array, y: Array) -> tuple[Array, Array]:
        dx = jnp.zeros_like(x * y)
        dy = jnp.zeros_like(x * y)
        for q, x0, y0, s in self.charges:
            rx, ry = x - x0, y - y0
            r2 = rx**2 + ry**2
            safe = jnp.where(r2 > 1e-30, r2, 1.0)
            fac = jnp.where(r2 > 1e-30, -2.0 * q * jnp.expm1(-r2 / (2 * s * s)) / safe, q / (s * s))
            dx = dx + fac * rx
            dy = dy + fac * ry
        return dx, dy
````

### FILE: vsandwich/quadrature.py
````python
"""Cuadratura Gauss-Legendre tensorial sobre [0, 1]^2."""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array


class Quad(NamedTuple):
    x: Array  # (n*n,)
    y: Array  # (n*n,)
    w: Array  # (n*n,)


def gauss_legendre_2d(n: int) -> Quad:
    t, w = np.polynomial.legendre.leggauss(n)
    t = 0.5 * (t + 1.0)
    w = 0.5 * w
    xx, yy = np.meshgrid(t, t, indexing="ij")
    ww = np.outer(w, w)
    return Quad(jnp.asarray(xx.ravel()), jnp.asarray(yy.ravel()), jnp.asarray(ww.ravel()))


def stratified_2d(key: Array, n: int) -> Quad:
    u = jax.random.uniform(key, (n, n, 2), dtype=jnp.float64)
    i = jnp.arange(n, dtype=jnp.float64)
    x = (i[:, None] + u[..., 0]) / n
    y = (i[None, :] + u[..., 1]) / n
    w = jnp.full((n * n,), 1.0 / (n * n), dtype=jnp.float64)
    return Quad(x.ravel(), y.ravel(), w)
````

### FILE: vsandwich/models.py
````python
"""Ansätze de prueba."""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

Params = list[tuple[Array, Array]]


def init_mlp(key: Array, sizes: list[int]) -> Params:
    params: Params = []
    for k, (n_in, n_out) in zip(jax.random.split(key, len(sizes) - 1), zip(sizes[:-1], sizes[1:])):
        scale = jnp.sqrt(2.0 / (n_in + n_out))  # Glorot normal
        w = scale * jax.random.normal(k, (n_in, n_out), dtype=jnp.float64)
        params.append((w, jnp.zeros((n_out,), dtype=jnp.float64)))
    return params


def mlp(params: Params, x: Array, y: Array) -> Array:
    h = jnp.stack([2.0 * x - 1.0, 2.0 * y - 1.0])
    for w, b in params[:-1]:
        h = jnp.tanh(h @ w + b)
    w, b = params[-1]
    return (h @ w + b)[0]


def phi_trial(params: Params, x: Array, y: Array) -> Array:
    return 16.0 * x * (1.0 - x) * y * (1.0 - y) * mlp(params, x, y)


def psi_trial(params: Params, x: Array, y: Array) -> Array:
    return mlp(params, x, y)
````

### FILE: vsandwich/functionals.py
````python
"""Funcionales duales del Cap. 11 (unidades gaussianas)."""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from .models import Params, phi_trial, psi_trial
from .problems import FOUR_PI, Problem
from .quadrature import Quad

_grad_phi = jax.grad(phi_trial, argnums=(1, 2))
_grad_psi = jax.grad(psi_trial, argnums=(1, 2))


def lower_bound(params: Params, prob: Problem, q: Quad) -> Array:
    def pt(x: Array, y: Array) -> Array:
        gx, gy = _grad_phi(params, x, y)
        return prob.rho(x, y) * phi_trial(params, x, y) - prob.eps(x, y) * (gx**2 + gy**2) / (2 * FOUR_PI)

    return jnp.sum(q.w * jax.vmap(pt)(q.x, q.y))


def d_field(params: Params, prob: Problem, x: Array, y: Array) -> tuple[Array, Array]:
    dpx, dpy = _grad_psi(params, x, y)
    return FOUR_PI * prob.cum_rho_x(x, y) + dpy, -dpx


def upper_bound(params: Params, prob: Problem, q: Quad) -> Array:
    def pt(x: Array, y: Array) -> Array:
        dx, dy = d_field(params, prob, x, y)
        return (dx**2 + dy**2) / (2 * FOUR_PI * prob.eps(x, y))

    return jnp.sum(q.w * jax.vmap(pt)(q.x, q.y))


def gap_residual(p_phi: Params, p_psi: Params, prob: Problem, q: Quad) -> Array:
    def pt(x: Array, y: Array) -> Array:
        gx, gy = _grad_phi(p_phi, x, y)
        dx, dy = d_field(p_psi, prob, x, y)
        e = prob.eps(x, y)
        return ((dx + e * gx) ** 2 + (dy + e * gy) ** 2) / (2 * FOUR_PI * e)

    return jnp.sum(q.w * jax.vmap(pt)(q.x, q.y))
````

### FILE: vsandwich/reference.py
````python
"""Referencia independiente: diferencias finitas (volúmenes finitos) en malla N x N."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .problems import Problem


def reference_energy(prob: Problem, n: int) -> float:
    h = 1.0 / (n + 1)
    xs = h * np.arange(1, n + 1)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    idx = lambda i, j: i * n + j  # noqa: E731

    eps = lambda x, y: np.asarray(prob.eps(np.asarray(x), np.asarray(y)))  # noqa: E731
    rho = np.asarray(prob.rho(X, Y))

    rows, cols, vals = [], [], []
    diag = np.zeros((n, n))
    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        xm = X + 0.5 * h * di
        ym = Y + 0.5 * h * dj
        c = eps(xm, ym) / h**2
        diag += c
        ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        ni, nj = ii + di, jj + dj
        ok = (ni >= 0) & (ni < n) & (nj >= 0) & (nj < n)
        rows.append(idx(ii[ok], jj[ok]))
        cols.append(idx(ni[ok], nj[ok]))
        vals.append(-c[ok])
    rows.append(idx(*np.meshgrid(np.arange(n), np.arange(n), indexing="ij")).ravel())
    cols.append(rows[-1])
    vals.append(diag.ravel())
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n * n, n * n))
    phi = spla.spsolve(A.tocsc(), 4.0 * np.pi * rho.ravel())
    return float(0.5 * np.sum(rho.ravel() * phi) * h**2)
````

### FILE: vsandwich/training.py
````python
"""Entrenamiento por Adam con decaimiento coseno. Reproducible (semilla explícita)."""
from __future__ import annotations

from typing import Callable

import jax
import optax
from jax import Array

from .models import Params


def fit(
    loss_fn: Callable[[Params, Array], Array],
    params: Params,
    steps: int,
    lr: float = 3e-3,
    log_every: int = 500,
    tag: str = "",
    seed: int = 0,
) -> tuple[Params, list[tuple[int, float]]]:
    sched = optax.cosine_decay_schedule(lr, steps, alpha=1e-3)
    opt = optax.adam(sched)
    state = opt.init(params)

    @jax.jit
    def step(p: Params, s: optax.OptState, key: Array) -> tuple[Params, optax.OptState, Array]:
        loss, g = jax.value_and_grad(loss_fn)(p, key)
        upd, s = opt.update(g, s, p)
        return optax.apply_updates(p, upd), s, loss

    hist: list[tuple[int, float]] = []
    keys = jax.random.split(jax.random.PRNGKey(seed), steps + 1)
    for i in range(steps + 1):
        params, state, loss = step(params, state, keys[i])
        if i % log_every == 0:
            hist.append((i, float(loss)))
            print(f"[{tag}] paso {i:6d}  loss = {float(loss): .8f}", flush=True)
    return params, hist
````

### FILE: vsandwich/fem_sandwich.py
````python
"""Sándwich certificado por elementos finitos Q1 (primal) y función de corriente (dual), 2D."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .problems import Problem

FOUR_PI = 4.0 * np.pi


@dataclass(frozen=True)
class QuadMesh:
    n: int
    order: int
    h: float
    X: np.ndarray
    Y: np.ndarray
    W: np.ndarray
    N: np.ndarray
    Ns: np.ndarray
    Nt: np.ndarray
    conn: np.ndarray

    @property
    def n_nodes(self) -> int:
        return (self.n + 1) ** 2

    @property
    def interior(self) -> np.ndarray:
        ij = np.arange(self.n_nodes)
        i, j = ij // (self.n + 1), ij % (self.n + 1)
        return (i > 0) & (i < self.n) & (j > 0) & (j < self.n)


def build_mesh(n: int, order: int = 6) -> QuadMesh:
    h = 1.0 / n
    t, w = np.polynomial.legendre.leggauss(order)
    t, w = 0.5 * (t + 1.0), 0.5 * w
    S, T = np.meshgrid(t, t, indexing="ij")
    W = np.outer(w, w)
    N = np.stack([(1 - S) * (1 - T), S * (1 - T), S * T, (1 - S) * T])
    Ns = np.stack([-(1 - T), (1 - T), T, -T])
    Nt = np.stack([-(1 - S), -S, S, (1 - S)])
    ie, je = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    X = (ie[..., None, None] + S[None, None]) * h
    Y = (je[..., None, None] + T[None, None]) * h
    nid = lambda i, j: i * (n + 1) + j  # noqa: E731
    conn = np.stack([nid(ie, je), nid(ie + 1, je), nid(ie + 1, je + 1), nid(ie, je + 1)], -1)
    return QuadMesh(n, order, h, X, Y, W, N, Ns, Nt, conn)


@dataclass(frozen=True)
class Fields:
    eps: np.ndarray
    rho: np.ndarray
    Dpx: np.ndarray
    Dpy: np.ndarray


def evaluate_fields(m: QuadMesh, prob: Problem) -> Fields:
    eps = np.asarray(prob.eps(m.X, m.Y))
    rho = np.asarray(prob.rho(m.X, m.Y))
    dpx, dpy = prob.particular_flux(m.X, m.Y)
    return Fields(eps, rho, np.asarray(dpx), np.asarray(dpy))


def stiffness(m: QuadMesh, c: np.ndarray) -> sp.csr_matrix:
    Ke = np.einsum("ijpq,pq,apq,bpq->ijab", c, m.W, m.Ns, m.Ns) + np.einsum(
        "ijpq,pq,apq,bpq->ijab", c, m.W, m.Nt, m.Nt
    )
    rows = np.repeat(m.conn[..., :, None], 4, -1)
    cols = np.repeat(m.conn[..., None, :], 4, -2)
    return sp.csr_matrix((Ke.ravel(), (rows.ravel(), cols.ravel())), shape=(m.n_nodes, m.n_nodes))


def _scatter(m: QuadMesh, ve: np.ndarray) -> np.ndarray:
    return np.bincount(m.conn.ravel(), weights=ve.ravel(), minlength=m.n_nodes)


def load_primal(m: QuadMesh, f: Fields) -> np.ndarray:
    return _scatter(m, np.einsum("ijpq,pq,apq->ija", f.rho, m.W, m.N) * m.h**2)


def ma_Ns(m: QuadMesh) -> np.ndarray:
    return m.Ns


def load_dual(m: QuadMesh, f: Fields) -> np.ndarray:
    ge = np.einsum("ijpq,pq,apq->ija", f.Dpx / f.eps, m.W, m.Nt) - np.einsum(
        "ijpq,pq,apq->ija", f.Dpy / f.eps, m.W, ma_Ns(m)
    )
    return _scatter(m, ge * m.h)


def c0_dual(m: QuadMesh, f: Fields) -> float:
    return float(np.sum(m.W * m.h**2 * (f.Dpx**2 + f.Dpy**2) / f.eps))


def _at_points(m: QuadMesh, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ue = u[m.conn]
    val = np.einsum("ija,apq->ijpq", ue, m.N)
    ux = np.einsum("ija,apq->ijpq", ue, m.Ns) / m.h
    uy = np.einsum("ija,apq->ijpq", ue, m.Nt) / m.h
    return val, ux, uy


def lower_bound(m: QuadMesh, f: Fields, phi: np.ndarray) -> float:
    v, px, py = _at_points(m, phi)
    return float(np.sum(m.W * m.h**2 * (f.rho * v - f.eps * (px**2 + py**2) / (2 * FOUR_PI))))


def d_components(m: QuadMesh, f: Fields, psi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    _, sx, sy = _at_points(m, psi)
    return f.Dpx + sy, f.Dpy - sx


def upper_bound(m: QuadMesh, f: Fields, psi: np.ndarray) -> float:
    dx, dy = d_components(m, f, psi)
    return float(np.sum(m.W * m.h**2 * (dx**2 + dy**2) / (2 * FOUR_PI * f.eps)))


def gap_residual(m: QuadMesh, f: Fields, phi: np.ndarray, psi: np.ndarray) -> float:
    _, px, py = _at_points(m, phi)
    dx, dy = d_components(m, f, psi)
    r = (dx + f.eps * px) ** 2 + (dy + f.eps * py) ** 2
    return float(np.sum(m.W * m.h**2 * r / (2 * FOUR_PI * f.eps)))


def solve_primal(m: QuadMesh, f: Fields) -> np.ndarray:
    K = stiffness(m, f.eps)
    b = load_primal(m, f)
    I = m.interior
    phi = np.zeros(m.n_nodes)
    phi[I] = spla.spsolve(K[I][:, I].tocsc(), FOUR_PI * b[I])
    return phi


def solve_dual(m: QuadMesh, f: Fields) -> np.ndarray:
    K1 = stiffness(m, 1.0 / f.eps)
    g = load_dual(m, f)
    psi = np.zeros(m.n_nodes)
    free = np.arange(1, m.n_nodes)
    psi[free] = spla.spsolve(K1[free][:, free].tocsc(), -g[free])
    return psi
````

### FILE: tests/test_sandwich.py
````python
"""Tests: la matemática debe verificarse antes de entrenar nada."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

import vsandwich  # noqa: F401
from vsandwich.functionals import d_field, gap_residual, lower_bound, upper_bound
from vsandwich.models import init_mlp, phi_trial
from vsandwich.problems import Problem
from vsandwich.quadrature import gauss_legendre_2d, stratified_2d
from vsandwich.reference import reference_energy

PROB = Problem()
SIZES = [2, 24, 24, 1]


def _params(seed: int):
    return init_mlp(jax.random.PRNGKey(seed), SIZES)


def test_cum_rho_matches_numerical_integral():
    ys = jnp.array([0.2, 0.5, 0.8])
    for x in (0.1, 0.4, 0.9):
        t, w = np.polynomial.legendre.leggauss(200)
        s = 0.5 * x * (t + 1.0)
        num = 0.5 * x * np.sum(w[:, None] * np.asarray(PROB.rho(jnp.asarray(s)[:, None], ys[None, :])), axis=0)
        np.testing.assert_allclose(np.asarray(PROB.cum_rho_x(x, ys)), num, rtol=1e-10, atol=1e-12)


def test_divergence_constraint_holds_for_any_psi():
    p = _params(3)
    div = lambda x, y: jax.jacfwd(lambda xx: d_field(p, PROB, xx, y)[0])(x) + jax.jacfwd(  # noqa: E731
        lambda yy: d_field(p, PROB, x, yy)[1])(y)
    for x, y in ((0.3, 0.4), (0.7, 0.2), (0.55, 0.9)):
        np.testing.assert_allclose(float(div(x, y)), float(4 * jnp.pi * PROB.rho(x, y)), rtol=1e-8, atol=1e-9)


def test_phi_vanishes_on_boundary():
    p = _params(1)
    for x, y in ((0.0, 0.3), (1.0, 0.7), (0.4, 0.0), (0.6, 1.0)):
        assert abs(float(phi_trial(p, x, y))) < 1e-14


def test_gap_identity_and_ordering_for_random_networks():
    q = gauss_legendre_2d(96)
    for s in range(3):
        pp, ps = _params(10 + s), _params(20 + s)
        L, U, G = lower_bound(pp, PROB, q), upper_bound(ps, PROB, q), gap_residual(pp, ps, PROB, q)
        np.testing.assert_allclose(float(U - L), float(G), rtol=1e-8)
        assert float(U) >= float(L)


def test_reference_converges_second_order():
    w = [reference_energy(PROB, n) for n in (31, 63, 127)]
    r = abs(w[0] - w[1]) / abs(w[1] - w[2])
    assert 2.5 < r < 6.0


def test_stratified_quadrature_is_unbiased_for_total_charge():
    exact = float(jnp.sum(gauss_legendre_2d(200).w * PROB.rho(*gauss_legendre_2d(200)[:2])))
    est = [float(jnp.sum((qq := stratified_2d(jax.random.PRNGKey(k), 64)).w * PROB.rho(qq.x, qq.y))) for k in range(40)]
    assert abs(np.mean(est) - exact) < 5 * np.std(est) / np.sqrt(len(est)) + 1e-4
````

### FILE: tests/test_fem_sandwich.py
````python
"""Tests del sándwich certificado por FEM: validez de las cotas para CUALQUIER phi_h, psi_h."""
from __future__ import annotations

import numpy as np

import vsandwich  # noqa: F401
from vsandwich.fem_sandwich import (
    build_mesh, evaluate_fields, gap_residual, lower_bound, solve_dual, solve_primal, upper_bound,
)
from vsandwich.problems import Problem

PROB = Problem()
W_REF = 0.666227


def _setup(n: int):
    m = build_mesh(n, order=8)
    f = evaluate_fields(m, PROB)
    return m, f, solve_primal(m, f), solve_dual(m, f)


def test_bracket_contains_reference():
    m, f, phi, psi = _setup(48)
    L, U = lower_bound(m, f, phi), upper_bound(m, f, psi)
    assert L <= W_REF <= U
    assert (U - L) / W_REF < 2e-2


def test_gap_identity():
    m, f, phi, psi = _setup(32)
    L, U, G = lower_bound(m, f, phi), upper_bound(m, f, psi), gap_residual(m, f, phi, psi)
    assert abs((U - L) - G) < 1e-9 * max(1.0, U)


def test_any_trial_gives_valid_bounds():
    m, f, phi, psi = _setup(24)
    rng = np.random.default_rng(0)
    L0, U0 = lower_bound(m, f, phi), upper_bound(m, f, psi)
    for _ in range(20):
        d = rng.normal(size=m.n_nodes) * 1e-2
        dphi = np.where(m.interior, d, 0.0)
        assert lower_bound(m, f, phi + dphi) <= L0 + 1e-13
        assert upper_bound(m, f, psi + d) >= U0 - 1e-13
    assert L0 <= W_REF <= U0


def test_gap_decreases_with_refinement():
    gaps = []
    for n in (16, 32, 64):
        m, f, phi, psi = _setup(n)
        gaps.append(upper_bound(m, f, psi) - lower_bound(m, f, phi))
    assert gaps[0] > gaps[1] > gaps[2]
````

### FILE: benchmarks/certified_cg_demo.py
````python
"""Demo de la Fase 2: sándwich FEM certificado y cotas POR ITERACIÓN de CG (primal y dual)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import vsandwich  # noqa: E402,F401
from vsandwich.fem_sandwich import (  # noqa: E402
    FOUR_PI, build_mesh, c0_dual, evaluate_fields, load_dual, load_primal, lower_bound,
    solve_dual, solve_primal, stiffness, upper_bound,
)
from vsandwich.problems import Problem  # noqa: E402

W_REF = 0.666227


def part_a() -> None:
    print("== A. Refinamiento (eps_max=5): L <= W <= U, con evaluación en cuadratura de orden 12")
    print(f"{'n':>5} {'L':>10} {'U':>10} {'(U-L)/W':>10} {'L<=Wref<=U':>11} {'t[s]':>7}")
    prev = None
    for n in (16, 32, 64, 128):
        t = time.perf_counter()
        ms = build_mesh(n, order=6)
        fs = evaluate_fields(ms, Problem())
        phi, psi = solve_primal(ms, fs), solve_dual(ms, fs)
        me = build_mesh(n, order=12)
        fe = evaluate_fields(me, Problem())
        L, U = lower_bound(me, fe, phi), upper_bound(me, fe, psi)
        g = (U - L) / W_REF
        ord_ = "" if prev is None else f"  orden≈{np.log2(prev / g):.2f}"
        print(f"{n:5d} {L:10.6f} {U:10.6f} {g:10.2e} {str(L <= W_REF <= U):>11} {time.perf_counter() - t:7.1f}{ord_}")
        prev = g


def pcg_certified(K, rhs, quad_obj, M_inv=None, iters=2000):
    x = np.zeros_like(rhs)
    r = rhs.copy()
    z = r if M_inv is None else M_inv * r
    p = z.copy()
    rz = r @ z
    out = [quad_obj(x, r)]
    for _ in range(iters):
        Kp = K @ p
        a = rz / (p @ Kp)
        x += a * p
        r -= a * Kp
        out.append(quad_obj(x, r))
        z = r if M_inv is None else M_inv * r
        rz_new = r @ z
        p = z + (rz_new / rz) * p
        rz = rz_new
    return x, np.array(out)


def part_b(eps_max: float, n: int = 64, order: int = 6) -> None:
    prob = Problem(eps_max=eps_max)
    m = build_mesh(n, order=order)
    f = evaluate_fields(m, prob)
    I = m.interior
    K = stiffness(m, f.eps)[I][:, I].tocsr()
    b = load_primal(m, f)[I]
    K1 = stiffness(m, 1.0 / f.eps)
    free = np.arange(1, m.n_nodes)
    K1 = K1[free][:, free].tocsr()
    g = load_dual(m, f)[free]
    c0 = c0_dual(m, f)

    L_obj = lambda x, r: b @ x - x @ (FOUR_PI * b - r) / (2 * FOUR_PI)  # noqa: E731
    U_obj = lambda x, r: (c0 + 2 * g @ x + x @ (-g - r)) / (2 * FOUR_PI)  # noqa: E731
    xs = {}
    for name, M in (("CG", (None, None)), ("PCG-Jacobi", (1 / K.diagonal(), 1 / K1.diagonal()))):
        _, Ls = pcg_certified(K, FOUR_PI * b, L_obj, M[0], iters=1200)
        _, Us = pcg_certified(K1, -g, U_obj, M[1], iters=1200)
        gap = Us - Ls
        floor = gap[-1]
        res = {}
        for tau in (10.0, 3.0, 1.2):
            k = int(np.argmax(gap <= tau * floor))
            res[tau] = k
        xs[name] = (floor, res, Ls[-1], Us[-1])
    print(f"\n== B. CG por iteración, eps_max={eps_max:g}, n={n} (cada iteración = 1 matvec primal + 1 dual)")
    print(f"   cotas convergidas: L={xs['CG'][2]:.6f}  U={xs['CG'][3]:.6f}  suelo de discretización (U-L)/W={xs['CG'][0] / xs['CG'][3]:.2e}")
    print(f"   {'método':>11} | iteraciones hasta brecha <= tau*suelo:  tau=10   tau=3   tau=1.2")
    for name, (floor, res, _, _) in xs.items():
        print(f"   {name:>11} |                                      {res[10.0]:6d} {res[3.0]:7d} {res[1.2]:8d}")


if __name__ == "__main__":
    part_a()
    for c in (5.0, 50.0):
        part_b(c)
````
