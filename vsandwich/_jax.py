"""Activación de JAX en float64. Solo lo importan `vsandwich.neural` y `vsandwich.quadrature.stratified`."""
from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_platforms", "cpu")
