# Entorno en Windows NATIVO (PowerShell), solo CPU. Alternativa: WSL2 + scripts/setup_env.sh.
#   powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1
#   (opcional) $env:LOCK = "1" antes, para instalar las versiones exactas de requirements-lock.txt
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
if (Get-Command py -ErrorAction SilentlyContinue) { py -3 -m venv .venv } else { python -m venv .venv }
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
if ($env:LOCK -eq "1") { & $py -m pip install -r requirements-lock.txt; & $py -m pip install -e . --no-deps }
else { & $py -m pip install -e ".[dev]" }
& $py -m ipykernel install --user --name vsandwich --display-name "Python (vsandwich)"
& $py -c "import platform, importlib; print('python', platform.python_version(), platform.platform()); [print(' ', m, importlib.import_module(m).__version__) for m in ('numpy','scipy','matplotlib','pandas','jax','jaxlib','optax','pytest')]"
Write-Host "Listo. Activa con: .\.venv\Scripts\Activate.ps1   y corre: powershell -File scripts\run_tests.ps1"
