---
name: estado
description: Resume el estado del proyecto (fase, veredictos, pendientes, cambios sin commit). Úsala al empezar una sesión o cuando el usuario pregunte en qué va el proyecto.
allowed-tools: Bash(git log*) Bash(git status*)
---

## Últimos commits

!`git log --oneline -n 10 2>/dev/null || echo "(sin repositorio git todavía)"`

## Cambios sin commit

!`git status --short 2>/dev/null`

## Instrucciones

Lee `docs/AFIRMACIONES.md` y las secciones "Pendientes" y "Declaración explícita de lo NO verificado" de `docs/INFORME_EJECUCION.md`.
Responde en español, en menos de 15 líneas: fase actual, veredictos (aprobadas/refutadas), qué no está verificado, el siguiente
paso recomendado y cualquier cambio sin commit.
