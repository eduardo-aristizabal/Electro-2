# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Solvers variacionales con brecha de dualidad certificada para electrostática de dieléctricos
#
# **Schwinger, *Classical Electrodynamics*, Cap. 11 · Proyecto de Electrodinámica 2 · Santiago Aristizábal**
#
# Notebook autocontenido de la Fase E (`PLAN_EJECUCION.md` v1.0, aprobado 2026-11-16). Cada sección sigue
# **afirmación → método → evidencia → veredicto**. Los umbrales de aceptación se fijaron **antes de medir** y no se
# modifican: una afirmación que no los cumple se marca **REFUTADA** con su medida. La tabla final de veredictos la
# genera este mismo notebook.

# %% [markdown]
# ## Configuración: dependencias, versiones, hilos, semilla y presupuesto
#
# Los hilos BLAS se fijan a 1 **antes** de importar NumPy (tiempos y redondeo reproducibles). `BUDGET_S = 900` s;
# con `EXTENDED = True` se admiten 1200 s y se añaden mallas $n=128$ al bloque de flujos equilibrados (§10).

# %%
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")

import importlib
import platform
import subprocess
import sys
import time

REQUIRED = {"numpy": "numpy", "scipy": "scipy", "matplotlib": "matplotlib", "pandas": "pandas", "jax": "jax[cpu]",
            "optax": "optax"}
_missing = [pip for mod, pip in REQUIRED.items() if importlib.util.find_spec(mod) is None]
if _missing:  # Colab / entorno limpio
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *_missing])

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

EXTENDED = False
BUDGET_S = 1200 if EXTENDED else 900
MASTER_SEED = 20261116
T0 = time.perf_counter()
SECTION_TIMES: dict[str, float] = {}


class section:
    """Cronómetro por sección (se imprime y se compara con la estimación del plan en la §13)."""

    def __init__(self, name: str):
        self.name = name

    def __enter__(self):
        self.t = time.perf_counter()

    def __exit__(self, *exc):
        SECTION_TIMES[self.name] = time.perf_counter() - self.t
        print(f"[{self.name}] {SECTION_TIMES[self.name]:.1f} s · acumulado {time.perf_counter() - T0:.0f} / {BUDGET_S} s")


print(f"Python {platform.python_version()} · {platform.platform()} · núcleos lógicos: {os.cpu_count()}")
for m in ("numpy", "scipy", "matplotlib", "pandas", "jax", "optax"):
    print(f"  {m:10s} {importlib.import_module(m).__version__}")

# %% [markdown]
# ### Código del paquete `vsandwich` v2
#
# Las celdas siguientes (plegadas) escriben el paquete en `./vsandwich_nb/`. Es el mismo código del bundle
# `vsandwich2_codigo.md`, con su batería de tests. El notebook no depende de nada externo.

# %%
from pathlib import Path

PKG_ROOT = Path("vsandwich_nb").resolve()


def _w(rel: str, text: str) -> None:
    p = PKG_ROOT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
