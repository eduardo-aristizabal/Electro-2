r"""Cuadratura estratificada aleatoria sobre $[0,1]^2$ (JAX): un punto uniforme por celda de una
rejilla $k\times k$, peso $1/k^2$. Estimador insesgado de $\int f$ para cualquier clave. Se
REMUESTREA en cada paso de entrenamiento (lección C5): con nodos fijos una red puede oscilar entre
nodos y fabricar una cota espuria.

Formas: puntos (k*k,), pesos (k*k,).
"""
from __future__ import annotations

from typing import NamedTuple

from .. import _jax  # noqa: F401  (float64)
import jax
import jax.numpy as jnp
import numpy as np


class PointSet(NamedTuple):
    x: jax.Array
    y: jax.Array
    w: jax.Array


def stratified_2d(key: jax.Array, k: int) -> PointSet:
    u = jax.random.uniform(key, (k, k, 2), dtype=jnp.float64)
    i = jnp.arange(k, dtype=jnp.float64)
    x = (i[:, None] + u[..., 0]) / k
    y = (i[None, :] + u[..., 1]) / k
    return PointSet(x.ravel(), y.ravel(), jnp.full((k * k,), 1.0 / (k * k)))


def gauss_legendre_grid(k: int) -> PointSet:
    """Gauss–Legendre tensorial GLOBAL de k x k nodos en [0,1]^2 (la cuadratura explotable de C5a)."""
    t, w = np.polynomial.legendre.leggauss(k)
    t, w = 0.5 * (t + 1), 0.5 * w
    X, Y = np.meshgrid(t, t, indexing="ij")
    return PointSet(jnp.asarray(X.ravel()), jnp.asarray(Y.ravel()), jnp.asarray(np.outer(w, w).ravel()))
