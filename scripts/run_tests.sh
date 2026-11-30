#!/usr/bin/env bash
# Corre la batería completa con hilos BLAS fijados a 1 (reproducibilidad de tiempos y redondeo).
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false"
cd "$(dirname "$0")/.."
python -m pytest -q "$@"
