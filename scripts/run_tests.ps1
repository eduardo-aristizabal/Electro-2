# Tests con hilos BLAS fijados a 1 (Windows nativo). Uso: powershell -ExecutionPolicy Bypass -File scripts\run_tests.ps1 [-x]
Set-Location (Join-Path $PSScriptRoot "..")
$env:OMP_NUM_THREADS = "1"; $env:OPENBLAS_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"
& .\.venv\Scripts\python.exe -m pytest -q @args
exit $LASTEXITCODE
