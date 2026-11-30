# Sándwich variacional certificado

**Solvers variacionales con brecha de dualidad certificada para electrostática de dieléctricos**
*(Schwinger, *Classical Electrodynamics*, Cap. 11 · Proyecto de Electrodinámica 2)*

[![tests](https://github.com/eduardo-aristizabal/Electro-2/actions/workflows/tests.yml/badge.svg)](https://github.com/eduardo-aristizabal/Electro-2/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue) ![licencia](https://img.shields.io/badge/licencia-MIT-green)

El funcional de energía de Schwinger, con dos campos independientes, se puede restringir de dos maneras. Imponer
$\mathbf D=-\varepsilon\nabla\varphi$ da un **máximo**, que es una cota inferior $L$. Imponer $\nabla\cdot\mathbf D=4\pi\rho$ da un **mínimo**, que es una cota
superior $U$. La brecha cumple

$$
U[\mathbf D]-L[\varphi]=\frac{1}{8\pi}\int_\Omega\frac{|\mathbf D+\varepsilon\nabla\varphi|^2}{\varepsilon}\ \ge 0
$$

y es un **certificado de error que no depende del solver**. Vale para cualquier par de campos de prueba, ya vengan de
la iteración 7 de un gradiente conjugado, de un recocido o de una red neuronal. **Certificar es independiente de resolver.**

![Diagrama 2](docs/figures/diagrama2_funcional.png)

## Qué contiene

| Componente | Descripción |
|---|---|
| `vsandwich/` | Paquete tipado: FEM Q1 primal, dual con función de corriente (fronteras mixtas), certificación con cuadratura independiente, Nédélec 3D con gauge, flujos equilibrados $RT_0$, dualidad magnética, solvers (CG/PCG, Gauss–Seidel, recocido) y Ritz neuronal en JAX |
| `tests/` | 80 tests: propiedad, soluciones manufacturadas, orden de convergencia, invariantes de escala, CG propio contra SciPy, gauge 3D |
| `notebook/sandwich_variacional.ipynb` | Notebook autocontenido y **ejecutado de cero** (≈4–5 min en CPU): postulados → lemas → teorema → 21 afirmaciones con umbrales fijados antes de medir → tabla de veredictos generada por el propio notebook |
| `results/*.json` | Veredictos y medidas (esquema `verdicts/1`) |
| `docs/` | Informe de ejecución, arquitectura, tabla de afirmaciones, figuras |

## Resultados destacados

| | |
|---|---|
| ![](docs/figures/fig02_c1b_convergencia.png) | ![](docs/figures/fig11_c4e_cotas_por_iteracion.png) |
| **C1b**: la brecha certificada converge con orden $1.997$ en el problema base (dieléctrico con contraste 5 y dos cargas). | **C4e**: cada iteración de CG es un certificado ($L_k\uparrow$, $U_k\downarrow$); parar por certificado ahorra ~75 % de iteraciones. |
| ![](docs/figures/fig12_c5_cuadratura_explotable.png) | ![](docs/figures/fig13_c6_ritz_vs_fem.png) |
| **C5**: con nodos de cuadratura fijos, una red "explota" la cuadratura y su "cota superior" cae a 0.004 cuando el valor real es 0.666; con remuestreo y evaluación independiente queda certificada. | **C6**: el Ritz neuronal certificado encierra la referencia en 5/5 semillas, pero el FEM llega a la misma brecha en ~1.4 % del tiempo. |
| ![](docs/figures/fig07_c3d_cilindro.png) | ![](docs/figures/fig16_c10_equilibrados.png) |
| **C3d**: cilindro dieléctrico en campo uniforme ($E_{\rm in}=2E_0/(\varepsilon+1)$); el bracket contiene el valor exacto en 16/16 casos. | **C10**: los flujos equilibrados (global y por parches) dan una cota con índice de eficacia ~2.2, frente a ~6 de la función de corriente. |

## Veredictos (umbrales fijados antes de medir; 17/21 aprobadas)

| Bloque | Aprobadas | Refutadas (con su medida y explicación en el notebook) |
|---|---|---|
| Validez y convergencia (C1a–C2b) | C1a, C1b, C2a, C2b | C2c: el indicador sigue al error **total**, no al primal solo |
| Física (C3a–C3d) | C3a, C3c | C3b (salto puntual de $D_n$ con interfaz no alineada, predicho), C3d (error de $E_x$ > 2 % con contraste ≥ 32) |
| Solvers (C4a–C4f) | C4a, C4b, C4c, C4e, C4f | C4d: el dual escala con el contraste como $c^{0.29}$, no $\sqrt c$ |
| ML científico (C5a–C6) | C5a, C5b, C6 | — |
| Extensiones (C8′, C9, C10) | dualidad magnética, 3D con Nédélec, flujos equilibrados | — |

Detalle completo: [`docs/AFIRMACIONES.md`](docs/AFIRMACIONES.md) e [`docs/INFORME_EJECUCION.md`](docs/INFORME_EJECUCION.md).

## Instalación y uso

Recomendado: Linux o **WSL2** (JAX en Windows nativo funciona solo en CPU y puede dar problemas).

```bash
bash scripts/setup_env.sh              # crea .venv e instala el paquete (+dev)
source .venv/bin/activate
bash scripts/run_tests.sh              # 80 tests (~1-2 min)
bash scripts/run_notebook.sh           # regenera y ejecuta el notebook de cero (~5 min)
```

Reproducción con las versiones exactas de la validación: `LOCK=1 bash scripts/setup_env.sh`.
Windows nativo: `powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1`.

Medidas por bloque (escriben `results/*.json`):

```bash
python scripts/validate_physics.py    # C1b, C2b, C2c, C3a–C3d
python scripts/validate_solvers.py    # C4a–C4e
python scripts/validate_neural.py     # C5a, C5b, C6
```

## Convenciones

Unidades gaussianas: $\nabla\cdot\mathbf D=4\pi\rho$, $\mathbf D=\varepsilon\mathbf E$, $\mathbf E=-\nabla\varphi$. En 2D, $\Omega=[0,1]^2$ y las energías y fuerzas son
por unidad de longitud en $z$. Tabla de conversión a SI en el Apéndice A del notebook (verificada con la ley de Coulomb).

## Referencias (verificar antes de citar formalmente)

Schwinger et al., *Classical Electrodynamics*, Cap. 11 · Prager y Synge (1947) · Braess y Schöberl (2008) · Ern y Vohralík (2015) ·
Nédélec (1980) · E y Yu (2018), Deep Ritz.

## Autor

Santiago Eduardo Aristizábal Montoya · Física, Universidad de Antioquia · Licencia [MIT](LICENSE).
