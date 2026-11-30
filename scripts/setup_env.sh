#!/usr/bin/env bash
# Crea el entorno virtual del proyecto (Linux / WSL2 / macOS; solo CPU).
#   bash scripts/setup_env.sh            # rangos de pyproject.toml (recomendado)
#   LOCK=1 bash scripts/setup_env.sh     # versiones exactas de requirements-lock.txt
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"
VENV="${VENV:-.venv}"
"$PY" -m venv "$VENV"
# shellcheck disable=SC1090
source "$VENV/bin/activate"
python -m pip install --upgrade pip
if [[ "${LOCK:-0}" == "1" ]]; then
    python -m pip install -r requirements-lock.txt
    python -m pip install -e . --no-deps
else
    python -m pip install -e ".[dev]"
fi
python -m ipykernel install --user --name vsandwich --display-name "Python (vsandwich)"
python - <<'PYEOF'
import importlib, platform
print("python", platform.python_version(), platform.platform())
for m in ["numpy", "scipy", "matplotlib", "pandas", "jax", "jaxlib", "optax", "pytest", "sympy", "jupytext", "nbconvert"]:
    print(f"  {m:12s}", importlib.import_module(m).__version__)
PYEOF
echo "Listo. Activa con: source $VENV/bin/activate  y corre: bash scripts/run_tests.sh"
