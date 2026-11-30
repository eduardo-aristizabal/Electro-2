#!/usr/bin/env bash
# Regenera la fuente percent, la convierte a .ipynb y la ejecuta de cero en un kernel limpio (~5 min en CPU).
# Proceso largo: si lo lanzas por SSH, úsalo dentro de tmux.
set -euo pipefail
cd "$(dirname "$0")/.."
# Activa el .venv si no hay uno activo (Scripts/ en Windows con Git Bash, bin/ en Linux/WSL).
if [ -z "${VIRTUAL_ENV:-}" ]; then
  if [ -f .venv/Scripts/activate ]; then source .venv/Scripts/activate
  elif [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/build_notebook.py
jupytext --to ipynb notebook/sandwich.py -o notebook/sandwich_variacional.ipynb
RUN=$(mktemp -d)
cp notebook/sandwich_variacional.ipynb "$RUN/"
( cd "$RUN" && jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=1500 \
    sandwich_variacional.ipynb --output sandwich_variacional.ipynb )
cp "$RUN/sandwich_variacional.ipynb" notebook/sandwich_variacional.ipynb
echo "Notebook ejecutado -> notebook/sandwich_variacional.ipynb"
