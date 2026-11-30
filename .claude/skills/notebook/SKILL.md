---
name: notebook
description: Regenera el notebook desde notebook/header.py + body.py + el paquete, lo ejecuta de cero en kernel limpio y revisa salidas, errores, figuras, veredictos y tiempo. Úsala después de cambiar el paquete o el cuerpo del notebook.
---

## Instrucciones

1. Recuerda al usuario que es un proceso largo (~5 min). Si la sesión es por SSH, sugiérele lanzarlo dentro de `tmux`.
2. Ejecuta `bash scripts/run_notebook.sh`.
3. Inspecciona `notebook/sandwich_variacional.ipynb` con un script de Python (no a ojo):
   - número de salidas `error` o con `Traceback` (debe ser 0);
   - número de imágenes PNG (deben ser 25);
   - la línea `N/21 afirmaciones APROBADAS · tiempo total T s` (T ≤ 900 s) y `Aplicaciones: k/3 APROBADAS`;
   - cualquier veredicto que haya cambiado respecto a `docs/AFIRMACIONES.md`.
4. Si cambió algún veredicto, explica por qué y **no** modifiques umbrales.
5. Si el usuario lo pide, regenera las figuras de `docs/figures/` a partir del notebook ejecutado y actualiza `docs/AFIRMACIONES.md`.
