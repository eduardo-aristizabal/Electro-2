r"""Funcionales del sándwich para redes (mismo $\varepsilon$, $\rho$ y $\mathbf D_p$ que el FEM: `xp=jnp`).

$L[\varphi_\theta]=\sum_iw_i[\rho\varphi_\theta-\varepsilon|\nabla\varphi_\theta|^2/8\pi]$,
$U[\mathbf D_\theta]=\sum_iw_i|\mathbf D_p+\mathrm{rot}\,\psi_\theta|^2/(8\pi\varepsilon)$,
$G=\sum_iw_i|\mathbf D_\theta+\varepsilon\nabla\varphi_\theta|^2/(8\pi\varepsilon)$ (identidad: $U-L=G$ con la misma regla).
Solo Dirichlet homogéneo (PB).
"""
from __future__ import annotations

from .. import _jax  # noqa: F401
import jax
import jax.numpy as jnp

from ..problems.problem import Problem
from ..quadrature.stratified import PointSet
from .models import Params, mlp, phi_net, value_and_spatial_grad

EIGHT_PI = 8.0 * jnp.pi


def _X(p: PointSet) -> jax.Array:
    return jnp.stack([p.x, p.y], -1)


def lower(params: Params, problem: Problem, pts: PointSet) -> jax.Array:
    v, gx, gy = value_and_spatial_grad(lambda X: phi_net(params, X), _X(pts))
    rho = problem.charge.density(pts.x, pts.y, jnp)
    eps = problem.dielectric(pts.x, pts.y, jnp)
    return jnp.sum(pts.w * (rho * v - eps * (gx**2 + gy**2) / EIGHT_PI))


def flux(params: Params, problem: Problem, pts: PointSet) -> tuple[jax.Array, jax.Array]:
    _, sx, sy = value_and_spatial_grad(lambda X: mlp(params, X), _X(pts))
    dx, dy = problem.charge.particular_flux(pts.x, pts.y, jnp)
    return dx + sy, dy - sx


def upper(params: Params, problem: Problem, pts: PointSet) -> jax.Array:
    dx, dy = flux(params, problem, pts)
    return jnp.sum(pts.w * (dx**2 + dy**2) / (EIGHT_PI * problem.dielectric(pts.x, pts.y, jnp)))


def gap(p_phi: Params, p_psi: Params, problem: Problem, pts: PointSet) -> jax.Array:
    _, gx, gy = value_and_spatial_grad(lambda X: phi_net(p_phi, X), _X(pts))
    dx, dy = flux(p_psi, problem, pts)
    e = problem.dielectric(pts.x, pts.y, jnp)
    return jnp.sum(pts.w * ((dx + e * gx) ** 2 + (dy + e * gy) ** 2) / (EIGHT_PI * e))
