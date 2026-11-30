---
name: verificar
description: Corre la suite completa de tests de vsandwich y resume qué pasó y qué no. Úsala antes de cada commit o push, o cuando el usuario pregunte si todo está en verde.
allowed-tools: Bash(bash scripts/run_tests.sh*) Bash(git status*) Bash(git diff --stat*)
---

## Estado de git

!`git status --short`

## Instrucciones

1. Asegúrate de que `.venv` está activo (si `python -c "import vsandwich"` falla, avísalo y propone `bash scripts/setup_env.sh`).
2. Ejecuta `bash scripts/run_tests.sh -x` con `OMP_NUM_THREADS=1`.
3. Reporta en español: número de tests, cuáles fallan (archivo::test y la línea clave del error) y la causa probable.
4. Si un fallo afecta a una afirmación de `docs/AFIRMACIONES.md`, **no** cambies el umbral: propón la corrección del código o
   documenta la refutación.
5. Termina con una línea: "LISTO PARA COMMIT" o "NO LISTO" con el motivo.
