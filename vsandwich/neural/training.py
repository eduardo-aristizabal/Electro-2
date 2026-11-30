r"""Entrenamiento de S semillas en paralelo (vmap) con Adam + decaimiento coseno (optax), lax.scan.

`Sampler(key) -> PointSet`: estratificado remuestreado (insesgado) o una regla fija (explotable).
La pérdida devuelta en cada paso es la del lote de ENTRENAMIENTO; la certificación siempre se hace
después con una cuadratura independiente y más fina (`evaluate`).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from .. import _jax  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
import optax

from ..problems.problem import Problem
from ..quadrature.stratified import PointSet, gauss_legendre_grid, stratified_2d
from . import functionals as F
from .models import Params, init_stack

Sampler = Callable[[jax.Array], PointSet]


@dataclass(frozen=True)
class TrainConfig:
    width: int = 32
    depth: int = 3
    steps: int = 1500
    lr: float = 3e-3
    k_train: int = 48       # rejilla estratificada k x k
    n_seeds: int = 5
    seed: int = 0


@dataclass(frozen=True)
class TrainResult:
    params: Params           # apilados (S, ...)
    losses: np.ndarray       # (S, steps): valor del funcional en el lote de entrenamiento
    seconds: float           # pared total (incluye compilación JIT)
    snapshots: tuple[Params, ...] = ()   # parámetros cada `snap_every` pasos (para curvas de evaluación)
    snap_steps: tuple[int, ...] = ()
    snap_seconds: tuple[float, ...] = ()


def stratified_sampler(k: int) -> Sampler:
    return lambda key: stratified_2d(key, k)


def fixed_sampler(k: int) -> Sampler:
    pts = gauss_legendre_grid(k)
    return lambda key: pts


def train(kind: str, problem: Problem, cfg: TrainConfig, sampler: Sampler, snap_every: int = 0) -> TrainResult:
    """kind = 'phi' (maximiza L) o 'psi' (minimiza U). Con `snap_every`, el entrenamiento se ejecuta en
    tramos (el mismo `scan` compilado una vez) y se guardan los parámetros al final de cada tramo."""
    sign, fn = {"phi": (-1.0, F.lower), "psi": (1.0, F.upper)}[kind]
    opt = optax.adam(optax.cosine_decay_schedule(cfg.lr, cfg.steps, alpha=1e-3))
    chunk = snap_every or cfg.steps
    assert cfg.steps % chunk == 0

    def loss(p: Params, pts: PointSet) -> jax.Array:
        return sign * fn(p, problem, pts)

    def run_chunk(p: Params, s, keys: jax.Array):
        def step(carry, k):
            p, s = carry
            val, g = jax.value_and_grad(loss)(p, sampler(k))
            upd, s = opt.update(g, s, p)
            return (optax.apply_updates(p, upd), s), sign * val
        (p, s), vals = jax.lax.scan(step, (p, s), keys)
        return p, s, vals

    k_init, k_run = jax.random.split(jax.random.PRNGKey(cfg.seed + (0 if kind == "phi" else 7919)))
    params = init_stack(k_init, cfg.n_seeds, cfg.width, cfg.depth)
    keys = jax.vmap(lambda k: jax.random.split(k, cfg.steps))(jax.random.split(k_run, cfg.n_seeds))  # (S, steps, 2)
    stepper = jax.jit(jax.vmap(run_chunk))
    state = jax.vmap(opt.init)(params)
    t0 = time.perf_counter()
    vals, snaps, snap_steps, snap_t = [], [], [], []
    for c in range(cfg.steps // chunk):
        params, state, v = stepper(params, state, keys[:, c * chunk:(c + 1) * chunk])
        vals.append(np.asarray(jax.block_until_ready(v)))
        if snap_every:
            snaps.append(params)
            snap_steps.append((c + 1) * chunk)
            snap_t.append(time.perf_counter() - t0)
    return TrainResult(params, np.concatenate(vals, axis=1), time.perf_counter() - t0, tuple(snaps), tuple(snap_steps),
                       tuple(snap_t))


def evaluate(kind: str, params: Params, problem: Problem, k: int) -> np.ndarray:
    """Cota de cada semilla con Gauss–Legendre global k x k (independiente del entrenamiento); (S,)."""
    fn = {"phi": F.lower, "psi": F.upper}[kind]
    pts = gauss_legendre_grid(k)
    return np.asarray(jax.jit(jax.vmap(lambda p: fn(p, problem, pts)))(params))


def seed_slice(params: Params, i: int) -> Params:
    return jax.tree_util.tree_map(lambda a: a[i], params)


__all__ = ["TrainConfig", "TrainResult", "train", "evaluate", "stratified_sampler", "fixed_sampler", "seed_slice", "jnp"]
