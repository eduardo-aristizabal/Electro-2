r"""Ansätze neuronales.

$\varphi_\theta=16x(1-x)y(1-y)\,\mathrm{MLP}_\theta(x,y)$ (Dirichlet homogéneo duro: condición esencial).
$\psi_\theta=\mathrm{MLP}_\theta(x,y)$, $\mathbf D_\theta=\mathbf D_p+\mathrm{rot}\,\psi_\theta$ ($\nabla\cdot\mathbf D_\theta=4\pi\rho$ por construcción).

Formas: entrada $X$ (B, 2) → capas ocultas (B, w) → salida (B,). Con `vmap` sobre semillas, los
parámetros llevan un eje inicial S y las activaciones son (S, B, w). Las derivadas espaciales se
obtienen con `jax.jvp` en lote (cada salida depende solo de su fila): una pasada hacia delante por
dirección, sin jacobianos (B, B).
"""
from __future__ import annotations

from typing import Callable

from .. import _jax  # noqa: F401
import jax
import jax.numpy as jnp

Params = list[tuple[jax.Array, jax.Array]]


def init_mlp(key: jax.Array, width: int, depth: int) -> Params:
    """Glorot normal; capas [2] + [width]*depth + [1]."""
    sizes = [2] + [width] * depth + [1]
    keys = jax.random.split(key, len(sizes) - 1)
    return [(jnp.sqrt(2.0 / (a + b)) * jax.random.normal(k, (a, b), dtype=jnp.float64), jnp.zeros((b,), jnp.float64))
            for k, a, b in zip(keys, sizes[:-1], sizes[1:])]


def init_stack(key: jax.Array, n_seeds: int, width: int, depth: int) -> Params:
    """Parámetros de S semillas apilados en el eje 0 (para `vmap`)."""
    return jax.vmap(lambda k: init_mlp(k, width, depth))(jax.random.split(key, n_seeds))


def mlp(params: Params, X: jax.Array) -> jax.Array:
    h = 2.0 * X - 1.0                      # (B, 2) en [-1, 1]^2
    for W, b in params[:-1]:
        h = jnp.tanh(h @ W + b)            # (B, w)
    W, b = params[-1]
    return (h @ W + b)[:, 0]               # (B,)


def phi_net(params: Params, X: jax.Array) -> jax.Array:
    x, y = X[:, 0], X[:, 1]
    return 16.0 * x * (1 - x) * y * (1 - y) * mlp(params, X)


def value_and_spatial_grad(f: Callable[[jax.Array], jax.Array], X: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """f(X), ∂_x f, ∂_y f en lote; formas (B,)."""
    ex = jnp.broadcast_to(jnp.array([1.0, 0.0]), X.shape)
    ey = jnp.broadcast_to(jnp.array([0.0, 1.0]), X.shape)
    v, fx = jax.jvp(f, (X,), (ex,))
    _, fy = jax.jvp(f, (X,), (ey,))
    return v, fx, fy
