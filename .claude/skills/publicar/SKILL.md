---
name: publicar
description: Checklist y pasos para publicar o actualizar el repositorio en la cuenta personal de GitHub del autor. Úsala cuando pida subir, publicar o hacer push del proyecto.
disable-model-invocation: true
---

## Instrucciones (pide confirmación antes de cada paso externo)

1. Ejecuta la skill `/verificar`; no publiques si hay tests en rojo.
2. Revisa que no se suban secretos ni archivos pesados: `git status`, tamaño de `notebook/*.ipynb` (< 5 MB) y `.gitignore`.
   Revisa también que no aparezcan nombres de clientes ni proyectos de su trabajo (`git grep -n -i` con los nombres que él te indique).
3. Verifica la autenticación con la cuenta **personal**: `gh auth status`. Si está en la corporativa o no hay sesión, guíalo con
   `gh auth login` (GitHub.com → HTTPS → navegador) y comprueba con `gh api user --jq .login`.
4. El repo ya existe: <https://github.com/eduardo-aristizabal/Electro-2>. Si falta el remoto:
   `git remote add origin https://github.com/eduardo-aristizabal/Electro-2.git`; luego `git push -u origin main`.
5. Comprueba que el badge del README apunte a `eduardo-aristizabal/Electro-2`.
6. Comprueba el CI: `gh run list --limit 3` y `gh run watch` si está en curso. Si falla, lee el log (`gh run view --log-failed`) y corrígelo.
7. Opcional: `gh repo edit --add-topic physics --add-topic finite-elements --add-topic variational-methods --add-topic jax`.
8. Termina con la URL del repositorio.
