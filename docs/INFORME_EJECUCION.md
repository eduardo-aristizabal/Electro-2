# INFORME_EJECUCION — Fase E (vsandwich v2)

**Ejecutor:** Claude Opus 5.5 (`claude-opus-5-5`) · **Plan:** `PLAN_EJECUCION.md` v1.0, APROBADO 2026-11-16 · **Inicio:** 2026-11-16
**Estado global:** FASE E COMPLETA (E0–E11) + E12 (aplicaciones C12–C14, 3/3, 2026-11-30). Puerta de la Sec. 8: 80 tests verdes (87 con E12), notebook ejecutado de cero, tabla de veredictos generada. R1–R5 aprobadas el 2026-11-16.

| Paso | Estado | Tests (suite completa) |
|---|---|---|
| E0 | HECHO | 6 |
| E1 | HECHO | 23 |
| E2 | HECHO | 31 |
| E3 | HECHO | 47 |
| E4 | HECHO (3 refutadas) | 52 |
| E5 | HECHO (1 refutada) | 60 |
| E6 | HECHO | 67 |
| E7 | HECHO | 70 |
| E8 | HECHO | 75 |
| E9 | HECHO (global y local) | 80 |
| E10 | HECHO (notebook de cero: 256 s / 900 s) | 80 |
| E11 | HECHO (bundle 78 archivos, reconstrucción verificada) | 80 |

---

## Revisión previa del plan (antes de escribir código)

Verificación simbólica (sympy 1.14, `check_plan_signs.py`, salida literal):

```
(a) L* - U* = 0
    dL/dt en phi* (v=x): 0      (v=x**2): 0      (v=sin(x)): 0
    signo opuesto: dL/dt = sigma_b/(2*pi)
(a) identidad U-L-gap = 0
(b) F=-dE*/dxs                                         =  0.119366207318922
    -(1/8pi) int E^2 d_xi eps (Sec 2.1, intermedia)     = -0.119366207318922
    -(1/8pi) int E^2 d_x  eps (traslación rígida)       =  0.119366207318922
    (eps-1)V^2/(8 pi d)                                 =  0.119366207318922
```

(a) Modelo 1D con $\Gamma_D=\{0\}$, $\Gamma_N=\{1\}$, $\rho=1+3x-2x^2$: el término $-\frac1{4\pi}\int_{\Gamma_N}\sigma_b\varphi$ de $L$ (Sec. 2.1) es **correcto**. (b) Losa S3a con borde tanh.

| # | Tipo | Dónde | Hallazgo | Resolución (APROBADA 2026-11-16) |
|---|---|---|---|---|
| R1 | **Error de signo** | Sec. 2.1 | $F_\xi=-\partial_\xi\mathcal E_*=+\frac1{8\pi}\int E^2\partial_\xi\varepsilon$ (el plan escribe $-$). La fórmula final $\mathbf F=-\frac1{8\pi}\int E^2\nabla\varepsilon$ y la de C3c son correctas | Se implementa $F_\xi=+\frac1{8\pi}\int E^2\partial_\xi\varepsilon$ |
| R2 | Ambigüedad | Sec. 2.2 / C3d | "$O(h^2)$ del dato a $\delta_q$" no es computable | $\tilde\varphi=\varphi_h+\mathcal R_h(g-I_hg)$ con traza exacta; se reporta $\delta_g$ |
| R3 | Ambigüedad | C3b | "caídas iguales" sin definir | $a=\frac12$, $\varphi_t=Vy$, $\mathcal E_*-L_t=\frac1{8\pi}\sum_i\varepsilon_ia_i(D/\varepsilon_i-V)^2$ |
| R4 | Ambigüedad | C3c (S3b) | geometría de la losa incompleta | $y\in[0.2,0.8]$, tanh de ancho 0.02 en $x$ e $y$, $x_s=0.5$, barrido $[0.3,0.7]$ |
| R5 | Menor | Sec. 2.3 / 3 | $g$ con doble significado; `Charge` solo 2D | `g_dir`, `f_dual`; Protocol `Charge3D` |

Observación: la constante de Poincaré $\sqrt2h/\pi$ (Sec. 2.8) es válida pero conservadora ($h/\pi$ es la óptima del cuadrado); se mantiene.

---

## E0 — Entorno y regresión · HECHO

**Qué se hizo:** venv solo CPU (2 núcleos, Linux), hilos BLAS a 1; bundle v1.0 reconstruido con `unpack.py` (14 archivos), 10 tests; `certified_cg_demo.py` congelado a precisión completa en `tests/data/baseline_v1.json` (`scripts/make_baseline_v1.py`); `pyproject.toml` con versiones exactas, `scripts/setup_env.sh`, `scripts/run_tests.sh`.

**Versiones:** Python 3.13.18 · numpy 2.5.5 · scipy 1.18.1 · matplotlib 3.11.2 · pandas 3.1.1 · jax/jaxlib 0.12.0.1 · optax 0.2.9 · pytest 9.2.0 · sympy 1.14.0 · jupytext 1.19.6 · nbconvert 7.17.2 · ipykernel 7.4.0.

**Evidencia:** v1.0 `10 passed`; tabla A.3 a precisión completa:

| $n$ | $L$ | $U$ | orden |
|---|---|---|---|
| 16 | 0.6558969987331087 | 0.6719016229617745 | — |
| 32 | 0.6636149802713246 | 0.6676209460354259 | 2.00 |
| 64 | 0.6655721224508044 | 0.6665780814125484 | 1.99 |
| 128 | 0.6660627855742904 | 0.6663145624719780 | 2.00 |

Tabla A.4 reproducida exactamente (CG 55/76/132, PCG-J 37/49/117 con $c=5$; 170/203/244 y 54/62/79 con $c=50$).

**Desviaciones:** D-E0-1 transcripción del bundle con docstrings acortados y sin `viability_exploratory.py` (lógica idéntica: A.3/A.4 bit a bit). D-E0-2 el JSON lo genera un script que reutiliza las funciones del demo. D-E0-3 A.2 (Ritz neuronal) no se reejecutó.

---

## E1 — Unidades, problemas y cuadratura · HECHO

**Qué se hizo**
- `units.py`: constantes y tabla gaussiano→SI.
- `problems/charges.py`: `Gaussian2D/3D` (carga total, no amplitud; rama de Taylor cerca de $r=0$), `SineCharge2D` (S1a), `ManufacturedS1b`, `ManufacturedC10`, `SineCharge3D` (3D-a), sumas. Una sola implementación de $\mathbf D_p$ con parámetro `xp` (NumPy o `jax.numpy`) para FEM y red.
- Formas cerradas de S1b y C10 derivadas con sympy ($\partial_xD_{p,x}-4\pi\rho\equiv0$). Hallazgo: también $W_{\rm S1b}=\pi/16$ (sympy).
- `problems/dielectrics.py` (Uniform, Scaled, SmoothDisk=PB, ProductSine=S1b/C10, TwoLayer=S2, SmoothSlab=S3 con $\partial_x\varepsilon$ analítica, Cylinder=S4, 3D), `boundary.py` (lado a lado; componentes conexas de $\overline{\Gamma_N}$), `problem.py` (valida $\mathbf D_p\cdot\mathbf n=0$ en $\Gamma_N$), `cases.py` (PB, S1a, S1b, S2, S3a, S3b, S4 con la solución exacta del plano, C10, 3D-a, 3D-b).
- `quadrature/gauss.py` (bloques tensoriales o por subcelda; cada `build_quadrature` crea arrays nuevos), `cutcell.py` (recta: partición exacta; círculo: subdivisión recursiva vectorizada), `stratified.py` (JAX).

**Evidencia** (`23 passed`):
- $\nabla\cdot\mathbf D_p=4\pi\rho$ por paso complejo en 202 puntos (incluido el centro de la gaussiana) para 5 cargas 2D y 2 3D: rtol $10^{-8}$ ✓.
- Flujo por 20 rectángulos aleatorios (GL 80 por lado): rtol $10^{-9}$ ✓.
- `total` vs integral numérica: rtol $10^{-12}$ ✓ (gaussianas integradas en $[-1,2]^d$).
- Área del disco $r=0.2$ con celdas cortadas, $\ell=6$: error $6.0\times10^{-9}$ a $n=64$ ✓; $3.6\times10^{-8}$ a $n=128$. **A $n=32$ el error es $1.6\times10^{-6}$ (no cumpliría $10^{-6}$)**; el test usa $n=64$. El error no es monótono en $\ell$ (p. ej. $n=64$: $\ell=6\to6\times10^{-9}$, $\ell=7\to3.6\times10^{-8}$): $\delta_q$ por niveles $\ell,\ell+1$ es un estimador grueso de este error, a tener en cuenta en S4.
- Partición recta exacta ($a=0.5$ y $0.37$): $\int\varepsilon$ a $10^{-14}$ ✓. Estratificada insesgada (40 claves, $<4$ errores típicos) ✓. Ley de Coulomb en SI con los factores de `units.py` a $10^{-9}$ ✓.

**Desviaciones:** D-E1-1 `quadrature/stratified.py` importa JAX (vía `vsandwich/_jax.py`) además de `neural/`; `vsandwich/__init__` sigue sin activarlo. D-E1-2 Neumann solo homogéneo con $\mathbf D_p\cdot\mathbf n=0$ (único caso del plan), validado al construir `Problem`. D-E1-3 `Charge.total` de las manufacturadas es $\int_\Omega\rho=2/\pi$ (forma cerrada por el teorema de la divergencia).

---

## E2 — FEM primal 2D · HECHO

**Qué se hizo:** `fem/mesh2d.py`, `fem/assemble2d.py` (un único ensamblador $\int c\nabla N_a\cdot\nabla N_b$ parametrizado por $c$, masa, cargas $\int fN_a$ e $\int\mathbf v\cdot\mathrm{rot}N_a$; matmul/einsum + COO, sin bucles por elemento), `fem/primal.py` (levantamiento de Dirichlet $I_hg$, nodos de $\Gamma_N$ libres), `solvers/base.py` (`LinearSystem`, `Budget`, `Trace`, `Solver`), `solvers/direct.py`, `benchmark/fits.py` (OLS log–log con IC t de Student; bootstrap por semillas).

**Evidencia** (`31 passed`):
- $K$ simétrica, $K\mathbf 1=0$; autovalor generalizado mínimo ($n=24$) dentro de $(\pi h)^2/6$ de $2\pi^2$ ✓.
- Orden 2 (S1a / S1b), $n=8\to128$: $W-L$ = 2.517e-3, 6.304e-4, 1.577e-4, 3.942e-5, 9.857e-6 (S1a); $\|\varphi-\varphi_h\|_\infty$ = 1.29e-2 … 5.02e-5. Pendientes en $[1.8,2.2]$ ✓ (C3a se mide formalmente en E4).
- Invariantes de escala ($\lambda=0.3,7$): rtol $10^{-10}$ ✓. S2 alineado: $L-\mathcal E_*=1.4\times10^{-17}$ ✓; no alineado ($a=0.37$, $n=16$): $L<\mathcal E_*$ ✓.
- Energía desde el residuo = forma cuadrática a $10^{-12}$ ✓.

**Desviaciones:** D-E2-1 `LinearSystem` usa `prolong` (matriz $n_{\rm nodos}\times n_{\rm dofs}$) en lugar de `free`, y añade `const`, `sign` (necesarios para los dofs maestros del dual y para $J$ desde el residuo).

---

## E3 — Dual 2D y certificación · HECHO

**Qué se hizo:** `fem/dual_stream.py` (Sec. 2.3: $K'$, $f$, $c_0$, término $\ell$ arista por arista y $\int_{\Gamma_D}g\,\mathbf D_p\cdot\mathbf n$; dofs maestros por componente de $\overline{\Gamma_N}$, gauge en la primera), `fem/certify.py` (`Bounds` con `gap`, `gap_cert`, `contains`; dos cuadraturas independientes 12/16 y niveles 6/7; aristas 16/24; corrección de traza R2; indicador local por elemento), `benchmark/runner.py`, `benchmark/adversary.py` (Nesterov sobre el funcional evaluado con la cuadratura de certificación), `scripts/make_reference.py`.

**Referencia PB** ($n=256$, 13 s): $[L_{256},U_{256}]=[0.6661855441750572,\ 0.6662485065611596]$, $\delta_q\le1.1\times10^{-16}$ (contiene el Richardson de FV 0.666227).

**Evidencia** (`47 passed`):
- **C1a** propiedad: 200/200/60 pares aleatorios ($n=8,16,32$; amplitudes log-uniformes en $[10^{-3},10^3]$): **0 violaciones**. Ataque adversario (500 pasos de Nesterov, $n=8,16$): 0 violaciones.
- **C1c** regresión v1.0: $|L-L_{v1}|\le5.6\times10^{-16}$, $|U-U_{v1}|=0$ en $n=16,32,64,128$ ✓.
- **C2a** identidad de la brecha (óptimos y vectores aleatorios; PB, S1b, S2-0.37, S3a, S4-c8): $\le10^{-10}\max(1,|U|)$ ✓ (medido ~$10^{-17}$).
- S3a (fronteras mixtas, signos de la Sec. 2.3): $L=\mathcal E_*$ a $10^{-12}$; $U\ge\mathcal E_*$; $\psi$ constante en cada pared y $\psi_{\rm izq}-\psi_{\rm der}=8\pi\mathcal E_*$ (flujo $=-4\pi CV$) a $2\times10^{-3}$ ✓.
- S2 alineado: $U-L=0$ y el intervalo contiene $\mathcal E_*$ ✓ (requirió el piso de redondeo, D-E3-1).
- Flujo de $\mathbf D_h$ con $\psi_h$ aleatorio por 20 rectángulos aleatorios = $4\pi Q$ a rtol $10^{-9}$ ✓.
- $\delta_q\le10^{-3}(U-L)$ en PB ($n=16,32,64$; medido $2.8\times10^{-13}$ y $1.9\times10^{-14}$) y S1b ✓.
- R2 (S4, $c=8$): $\delta_g$ = 8.9e-6, 2.1e-6, 5.2e-7 para $n=16,32,64$ (orden 2) ✓; con $\tilde\varphi$ la identidad de la brecha vale exactamente.

**Desviaciones:** D-E3-1 piso de redondeo $64u\sum|w_if_i|$ sumado a $\delta_q$. D-E3-2 `certify(problem, mesh, cq, sys_p, trace_p, sys_d, trace_d)` necesita los sistemas para expandir los iterados (firma ampliada respecto a la Sec. 3).

---

## E4 — Validación física · HECHO

**Qué se hizo:** `benchmark/metrics.py` (`Verdict`, `VerdictLog`, JSON `verdicts/1`), `benchmark/claims_fem.py` (C1b, C2b, C2c, C3a–C3d con umbrales literales), `fem/forces.py` (Hellmann–Feynman con el signo corregido R1), `scripts/validate_physics.py` → `results/physics.json`, `scripts/bundle.py`. Bundle provisional `vsandwich2_codigo.md` subido al Project (47 archivos; reconstruido en un directorio limpio: `52 passed`).

**Veredictos** (umbrales fijados antes de medir; tiempo total ≈ 40 s):

| ID | Veredicto | Medida |
|---|---|---|
| C1b | APROBADA | pendiente de $U-L$ vs $h$ ($n=16\to256$): 1.997 [1.995, 1.999]; intervalos anidados |
| C2b | APROBADA | S1a: $W-L=1.577\times10^{-4}$, $U-W=7.883\times10^{-4}$; S1b: $1.577\times10^{-4}$, $1.137\times10^{-3}$; suma exacta |
| C2c | **REFUTADA** | Spearman(indicador, error primal) $=-0.370$; eficacia $(U-L)/(W-L)=8.21$ ($n=32$) |
| C3a | APROBADA | S1a: $\|e\|_\infty$ 2.002, $W-L$ 1.999; S1b: 2.001, 1.998 |
| C3b | **REFUTADA** (parte no alineada) | alineado: $U-L=0$, salto $2.4\times10^{-14}$, trial vs fórmula $2\times10^{-17}$ ✓; no alineado: contiene $\mathcal E_*$ 4/4 ✓, pendiente del salto 0.000 ✗ |
| C3c | APROBADA | S3a: tres vías a $1.4\times10^{-15}$ ($F=0.119366$); S3b ($n=128$): $|F_{DF}-F_{HF}|/F_{HF}=7.4\times10^{-6}$, $F=0.03540>0$ |
| C3d | **REFUTADA** (parte de $E_x$) | err. de $E_x$ a $n=128$: 0.17 % ($c=2$), 1.18 % (8), **2.17 % (32)**, **2.77 % (128)**; pendientes 0.90, 1.00, 1.10, 1.15 ✓; contiene $\mathcal E_*$ 16/16 ✓ |

**Discusión de las refutaciones (sin cambiar umbrales):**
- **C2c.** No es un bug: el indicador suma la brecha a $3\times10^{-17}$, y su Spearman con el error local *total* (primal + dual) es **1.00** ($n=16,32,64$); con el error dual solo, 0.86. Con $\mathbf D_p=(4\pi\int_0^x\rho,0)$ (Sec. 2.4 para manufacturadas) el error dual es ~7× el primal ($U-W=1.14\times10^{-3}$ vs $W-L=1.58\times10^{-4}$) y domina el indicador. Es la misma lección de la propuesta (Sec. 3.4): un $\mathbf D_p$ no local degrada la cota superior. El indicador mide bien el error **total**; como estimador del error **primal** solo es eficaz si el dual es igual de bueno.
- **C3b no alineado.** Predicho antes de medir: dentro de un elemento Q1 $\partial_y\varphi_h$ es continua, así que el salto puntual de $D_y$ en $y=a$ es $(\varepsilon_2-\varepsilon_1)|\partial_y\varphi_h|=O(1)$. La continuidad de $D_n$ es natural solo en sentido débil. Curiosidad medida: con interfaz horizontal $\mathbf D^*$ es constante y $\psi^*$ lineal, de modo que $U=\mathcal E_*$ exactamente aunque la interfaz no esté alineada.
- **C3d.** El error de $E_x$ en el núcleo es $O(h)$ con constante creciente en $c$ (interfaz no ajustada). A $n=128$ el umbral del 2 % solo se cumple para $c\le8$; la convergencia de orden 1 y la certificación sí se cumplen.

**Desviación:** D-E4-1 en C3c, $\mathcal E_*(x_s)$ para la diferencia centrada se toma de $L_h$ (Hellmann–Feynman discreto exacto), como fijó R4.

---

## E5 — Solvers y tiempo hasta el certificado · HECHO

**Qué se hizo:** `solvers/cg.py` (CG/PCG propio, traza con energía desde el residuo), `precond.py` (Jacobi, ILU vía `spilu`), `stationary.py` (Gauss–Seidel multicolor vectorizado con coloreado voraz), `annealing.py` (Metropolis multicolor, enfriamiento geométrico, semilla explícita), `benchmark/claims_solvers.py`, `scripts/validate_solvers.py` → `results/solvers.json`.

**Tests** (`60 passed`): C4f — CG propio vs `scipy.sparse.linalg.cg` y directo, primal y dual: error relativo $\le10^{-7}$ e iteraciones $\pm2$ ✓; monotonía $L_k\uparrow$, $U_k\downarrow$ (CG, PCG-J, PCG-ILU) y certificación independiente de iterados submuestreados ✓; coloreado propio ($\le9$ colores) y GS converge ✓; recocido determinista con semilla ✓; energía desde el residuo = forma cuadrática a $10^{-11}$ ✓.

**Veredictos:**

| ID | Veredicto | Medida |
|---|---|---|
| C4a | APROBADA | CG, $\varepsilon=1$, $n=16\to256$: 33, 66, 133, 269, 545 iteraciones; pendiente 1.012 [1.005, 1.019] |
| C4b | APROBADA | GS, $n=16,32,64$: 274, 1092, 4366 barridos; pendiente 1.997 [1.980, 2.014] |
| C4c | APROBADA | $n=32$, 5 semillas: SA mediana $2.3\times10^{-7}$ vs CG $8.4\times10^{-16}$ a 5000 matvecs (razón $2.8\times10^{8}$). SA a 50/200/1000: 0.74 / 0.17 / $3\times10^{-3}$ |
| C4d | **REFUTADA** | $n=64$, $c=2\dots512$: CG primal 0.435 [0.419, 0.451] ✓; **CG dual 0.286 [0.188, 0.384]** ✗; PCG-J primal $-0.005$ y dual $0.000$ ✓ |
| C4e | APROBADA | CG monótono; $k(\tau{=}3)$ = 76 vs $k(\mathrm{rtol})$ = 339 ($c=5$); 203 vs 796 ($c=50$) |

Tabla $T(\tau)$ ($n=64$; iteraciones / segundos, mediana de 3, incluye montaje):

| $c$ | método | $\tau=10$ | $\tau=3$ | $\tau=1.2$ |
|---|---|---|---|---|
| 5 | CG | 55 / 0.007 | 76 / 0.010 | 132 / 0.017 |
| 5 | PCG-Jacobi | 37 / 0.017 | 49 / 0.022 | 117 / 0.053 |
| 5 | PCG-ILU ($10^{-4}$) | 1 / 0.042 | 1 / 0.042 | 2 / 0.043 |
| 5 | Gauss–Seidel | 352 / 0.16 | 898 / 0.35 | >3000 |
| 50 | CG | 170 / 0.018 | 203 / 0.022 | 244 / 0.026 |
| 50 | PCG-Jacobi | 54 / 0.007 | 62 / 0.008 | 79 / 0.010 |
| 50 | PCG-ILU | 1 / 0.041 | 2 / 0.042 | 2 / 0.042 |
| 50 | Gauss–Seidel | >3000 | >3000 | >3000 |

Las iteraciones de CG y PCG-J **reproducen exactamente la Tabla A.4** de la propuesta (hipótesis de una corrida → confirmada). Lectura: con $c=5$ el CG sin precondicionar gana en tiempo (Jacobi no compensa su coste a esta escala); con $c=50$ Jacobi gana por 2.7×. El ILU con umbral $10^{-4}$ es casi una factorización completa: converge en 1–2 iteraciones, y el tiempo lo domina su montaje.

**Discusión de C4d:** el dual (coeficiente $1/\varepsilon$, condicionamiento complementario) escala más suave que $\sqrt c$; H2 queda refutada para el dual, como el plan admitía. Jacobi aplana por completo el escalado en ambos.

**Desviaciones:** D-E5-1 GS multicolor (4 colores interiores en Q1) en vez de rojo–negro. D-E5-2 la temperatura del recocido se escala con $\max|x^*|$ (oráculo: mejor caso para el recocido, lo que refuerza C4c). **D-E5-3** C4a/C4b se midieron primero con S1a y resultó un diseño **degenerado**: $\sin\pi x\sin\pi y$ es autovector exacto de $K_h$ y CG converge en 1 iteración. Se usan las cargas de PB con $\varepsilon=1$ (el caso genérico de la propuesta A.5); el umbral no se tocó. D-E5-4 en $T(\tau)$ se suma el tiempo de montaje (ILU, coloreado).

---

## E6 — Cuadratura explotable y Ritz neuronal · HECHO

**Qué se hizo:** `neural/models.py` (MLP Glorot; $\varphi_\theta=16x(1-x)y(1-y)\,\mathrm{MLP}$; derivadas espaciales por `jvp` en lote), `neural/functionals.py` ($L$, $U$, $G$ con el MISMO $\varepsilon,\rho,\mathbf D_p$ que el FEM vía `xp=jnp`; se eliminó `cum_rho_x`), `neural/training.py` (5 semillas en paralelo con `vmap`, pasos con `lax.scan`, Adam + coseno; muestreador estratificado remuestreado o regla fija), `benchmark/claims_neural.py`, `scripts/validate_neural.py` → `results/neural.json`.

**Formas de tensores:** $X$ $(B,2)$ → ocultas $(B,32)$ ×3 → salida $(B,)$; con semillas $(S,B,\cdot)$, $S=5$, $B=48^2=2304$ (entrenamiento) o $160^2$ / $240^2$ (evaluación).

**Hiperparámetros:** los del plan sin cambios (ancho 32, profundidad 3, 1500 pasos, lr $3\times10^{-3}$, estratificada 48×48). Tiempo: $\varphi$ 36 s, $\psi$ 33 s (5 semillas, compilación incluida); E6 completo 83 s.

**Tests** (`67 passed`): $\nabla\cdot\mathbf D_\theta=4\pi\rho$ con `jax.jacfwd` para $\psi$ aleatorio (rtol $10^{-8}$) ✓; $\varphi_\theta=0$ en la frontera ($<10^{-14}$) ✓; identidad de la brecha con redes aleatorias (rtol $10^{-10}$) ✓; estimador estratificado de $U$ insesgado (40 claves) ✓; $\mathbf D_p$ NumPy = JAX a $10^{-14}$ ✓.

**Veredictos:**

| ID | Veredicto | Medida |
|---|---|---|
| C5a | APROBADA | semillas con explotación: 5/5; U_train=[0.0517, 0.0213, 0.0042, 0.0066, 0.0186], U_160=[10.9147, 9.91, 9.956, 7.3395, 12.3595] |
| C5b | APROBADA | U_160>=L_256: 5/5; |U_160-U_240|/U máx 1.4e-10; |media(U_train,100)-U_160|/U máx 0.04% |
| C6 | APROBADA | válidas 5/5; brecha relativa mediana 3.49e-03; red 13.9 s/semilla vs FEM n=48 0.196 s (razón 1.4e-02) |

Lectura: con Gauss–Legendre fijo 16×16 (256 nodos frente a ~2200 parámetros), $\psi$ anula $\mathbf D_\theta$ en los nodos: la "cota superior" de entrenamiento cae a 0.004–0.05 (el valor real es $\approx0.666$), y la evaluación independiente da 7–12. Con remuestreo, la red certificada encierra la referencia en 5/5 semillas, con brecha relativa mediana $3.5\times10^{-3}$. Aun así, el FEM llega a la misma brecha certificada en ~1.4 % del tiempo por semilla ($n=48$, 0.2 s), y eso contando el tiempo de la red de forma favorable (pared/5). La hipótesis RQ3/H3 (≥2 órdenes en problema directo único) queda en ~1.9 órdenes.

---

## E7 — Dualidad magnética (C8′) · HECHO

**Qué se hizo:** `magnetostatics.py`, un módulo delgado que reutiliza los ensambladores eléctricos ($\varepsilon\leftrightarrow1/\mu$, $\rho\leftrightarrow j/c$). $E_{\rm mag}[A]$, $E_{\rm mag}[\mathbf B]$ y la brecha magnética se evalúan con sus **propias** fórmulas (no vía $L,U$), para que la comprobación del isomorfismo no sea circular. `claims_em.c8`.

**Evidencia** (`70 passed`): $E_{\rm mag}[A_h]=-L$ y $E_{\rm mag}[\mathbf B_h]=-U$ a $10^{-12}$; identidad $E[A]-E[\mathbf B]=\frac1{8\pi}\int|\mathbf B-\nabla\times\mathbf A|^2$ a $10^{-10}$; **extremos invertidos**: 20 perturbaciones aleatorias SUBEN $E[A]$ (mínimo) y BAJAN $E[\mathbf B]$ (máximo) ✓.

| ID | Veredicto | Medida |
|---|---|---|
| C8′ | APROBADA | $W_{\rm mag}\in[1.443218,\ 1.443664]$ ($n=128$); isomorfismo 0.0; identidad $3.9\times10^{-16}$; pendiente 1.994 [1.985, 2.003] |

**Hallazgo/corrección (D-E7-1):** con permeabilidad variable el isomorfismo correcto es $\mathbf D\leftrightarrow(H_y,-H_x)$, con $\mathbf B=\mu\mathbf H$ y vínculo dual $\nabla\times\mathbf H=4\pi\mathbf j/c$. El $\mathbf D\leftrightarrow(B_y,-B_x)$ de la Sec. 2.6 vale solo con $\mu=1$ (el caso de C8′). Mi primera implementación usaba $\mathbf B$ y el test con $\mu(\mathbf r)$ la detectó ($W_{\rm inf}>W_{\rm sup}$); corregida y verificada.

---

## E8 — 3D con potencial vector (C9) · HECHO

**Qué se hizo:** `fem/mesh3d.py` (Q1 trilineal, primal 3D, cuadratura tensorial), `fem/nedelec3d.py` (12 funciones de arista por hexaedro, rotacionales en $RT_{[0]}$, numeración global, gradiente discreto, árbol "peine" con $(n+1)^3-1$ aristas), `fem/dual_vector.py` (dual con gauge árbol–coárbol + PCG-Jacobi, y gauge singular con CG desde $a_0=0$; defecto de flujo por celda), `claims_em.c9`. Resolver con Gauss 4, certificar con 8 y 10.

**Tests** (`75 passed`): $\nabla\cdot(\nabla\times\mathbf N_a)=0$ por paso complejo a $10^{-12}$, con control positivo; continuidad tangencial entre vecinos en las 3 direcciones; $K'G=0$ y $g\perp\mathrm{im}\,G$; árbol de tamaño $N_{\rm nodos}-1$; gauges distintos pero $U$ igual a $10^{-8}$; identidad de la brecha 3D a $10^{-10}$; 3D-a encierra $3\pi/64$.

| ID | Veredicto | Medida |
|---|---|---|
| C9 | APROBADA | div por celda máx $3.3\times10^{-10}$; 3D-a contiene $3\pi/64$ en $n=4,8,12,16$; pendiente 1.971 [1.943, 1.999]; 0/200 violaciones; gauge $2.1\times10^{-16}$ (20 s) |

3D-a: $[L,U]$ = [0.13968, 0.26309], [0.14537, 0.17720], [0.14642, 0.16065], [0.14679, 0.15481] para $n=4,8,12,16$ ($W=0.147262$). 3D-b ($n=16$): [2.09606, 2.13472].

**Incidencia corregida (D-E8-1):** el primer test de $\nabla\cdot\nabla\times=0$ pasaba de forma **vacía** (los arrays reales descartaban la parte imaginaria del paso complejo). Lo detecté por un aviso `ComplexWarning`; `nedelec_values` ahora respeta el dtype, y el test incluye un control positivo.

---

## E9 — Flujos equilibrados (C10) · HECHO (global y local)

**Qué se hizo:** `fem/equilibrated.py`: (a) global (punto de silla $RT_{[0]}$, directo disperso); (b) local (Braess–Schöberl / Ern–Vohralík), con los $(n+1)^2$ problemas de parche resueltos **en lote** (12 ranuras de arista por parche con máscaras, pseudoinversa del KKT $16\times16$); estimador $\eta_F$, $\eta_{\rm osc}$ (Payne–Weinberger $\sqrt2h/\pi$), $U_{\rm eq}$. `claims_em.c10`; $W$ de las manufacturadas por Gauss–Legendre global 200×200, independiente (confirma $W_{\rm C10}=\pi/16$ a $10^{-13}$).

**Tests** (`80 passed`): continuidad normal y divergencia de $RT_{[0]}$; estructura de parches (interior 4 aristas, lateral 3 o 4 junto a esquinas, esquina 2); equilibrado y cota superior global y local; energías manufacturadas.

| ID | Veredicto | Medida |
|---|---|---|
| C10 | APROBADA | $\|\nabla\cdot\boldsymbol\sigma_h-\Pi_0f\|_\infty\le1.3\times10^{-11}$; $U_{\rm eq}\ge W$ 6/6; índices global/local en [2.13, 2.63] (función de corriente con $\mathbf D_p$ no local: 6.00–6.20) |

Detalle (S1a / C10-pert, $n=16,32,64$): índice global = local = 2.53, 2.26, 2.13 / 2.63, 2.33, 2.18. El índice baja hacia 2 con $h$: $\eta_{\rm osc}=O(h)$ se suma a $\eta_F$ antes de elevar al cuadrado.

**Observación:** con estos datos, el local reproduce al global en los 3 dígitos impresos, a coste lineal. El flujo equilibrado da una cota **mucho más ajustada** que la función de corriente con $\mathbf D_p=(4\pi\int\rho,0)$ (índice ~2.2 vs ~6). Es la otra cara de C2c: el cuello de botella de la cota superior está en $\mathbf D_p$, no en el método dual.

**Desviaciones:** D-E9-1 $\min_K\varepsilon$ sobre los puntos de cuadratura de orden 12 (aproximación). D-E9-2 la compatibilidad de los parches exige integrar sus cargas con la misma cuadratura que resolvió $\varphi_h$ (orden 6); el residuo frente a $\Pi_0f$ de orden 12 se reporta ($\le1.3\times10^{-11}$). D-E9-3 el bloque local cuesta segundos, así que en el notebook se ejecuta siempre (lo exige C10); `EXTENDED` solo añade $n=128$ como información.

---

## E10 — Notebook · HECHO

**Qué se hizo:** `notebook/header.py` + `notebook/body.py` → `scripts/build_notebook.py` → `notebook/sandwich.py` (percent, con el paquete incrustado en celdas plegadas que escriben `./vsandwich_nb/`) → `jupytext --to ipynb` → `jupyter nbconvert --execute` en kernel limpio. `viz/style.py` usa una paleta derivada de Okabe–Ito **validada** con el validador de paletas en tema claro y oscuro (los 5 checks en PASS); la tinta es gris #808080 y el fondo transparente. `viz/figures.py` contiene las 16 figuras y los 2 diagramas. La celda inicial instala lo que falte (Colab), fija hilos, semilla maestra y presupuesto, y comprueba que `vsandwich` se importa desde la copia del notebook.

**Evidencia (ejecución final de cero, sola en la máquina):** 0 errores, 18 imágenes, **tiempo total 256 s** de 900 s. Tiempos por sección (aprox., s): §2 37 · §3 17 · §4 29 · §5 22 · §6 88 · §7 36 · §8 4 · §9 21 · §10 4. La tabla final de veredictos la genera el notebook: **17/21 APROBADAS**.

**Incidencias corregidas durante E10:** mathtext exige `\mathbf{D}` con llaves (3 figuras no se renderizaban en la primera ejecución); etiquetas menores de ejes log solapadas; cajas del Diagrama 1 solapadas; en la Fig. 16 las curvas global y local coinciden (marcadores huecos). Una ejecución intermedia compartió CPU con otro proceso y sus tiempos se descartaron; la definitiva se hizo sola.

**Desviaciones:** D-E10-1 en lugar de `%%writefile` se usan celdas Python `_w(ruta, texto)`, equivalentes y robustas al formato percent (las celdas mágicas chocan con el delimitador `# %%`). D-E10-2 el entrenamiento se hace por tramos de 100 pasos (mismo `scan` compilado) para guardar instantáneas (Figs. 12–13); `results/neural.json` se regeneró con este código. Medida limpia: C6 = 12.5 s/semilla vs FEM 0.17 s (razón $1.4\times10^{-2}$). D-E10-3 `EXTENDED` solo añade $n=128$ a C10 (informativo), porque el bloque local cuesta segundos.

## E11 — Empaquetado y traspaso · HECHO

- `vsandwich2_codigo.md` (v2.0.0, 78 archivos, 294 KiB) en el Project. Verificado: desempaquetado en un directorio limpio → **80 tests verdes**, y `build_notebook.py` regenera `notebook/sandwich.py` **idéntico byte a byte** al usado en la ejecución.
- `notebook_sandwich.py` (fuente percent completa) en el Project.
- `sandwich_variacional.ipynb` ejecutado, con salidas, guardado en `Escritorio\Semestre 2026-1\Electro 2\Simulación Electro 2\` (la carpeta no existía; se creó dentro de Electro 2 tras conceder Santiago el acceso).

---

## E12 — Aplicaciones físicas (C12–C14) · HECHO

**Registro previo:** física, mallas y umbrales en `docs/PLAN_APLICACIONES.md`, commiteado (`555c241`) antes de escribir el código de
medida. Las 21 afirmaciones originales y sus umbrales no se tocaron; las nuevas van en una tabla aparte (Tabla 14 del notebook).

**Qué se hizo:**
- `Checkerboard`, `SquareInclusion`, `DiskArray` y la interfaz `Circles`.
- Casos en `cases.py`.
- `fem/forces.py::charge_force`: Hellmann–Feynman respecto a la posición de la carga.
- `theory.py`: Wiener, HS 2D, MG, Rayleigh (a verificar), los exponentes de Meixner y del cruce de tablero, y las imágenes.
- `benchmark/claims_apps.py`, `viz/figures_apps.py` (Figs. 17–23), la §11 del notebook y `scripts/validate_apps.py` → `results/apps.json`.
- 7 tests nuevos (87 en total):
  - Wiener ⊇ FEM como teorema.
  - $\varepsilon$ constante por elemento cuando hay alineación.
  - `Circles` frente a `Circle` y su área.
  - Raíces de $\lambda$.
  - HS ⊂ Wiener y MG = HS⁻.
  - `charge_force` frente a la diferencia centrada de $L_h$.
  - Escalamiento $F(\varepsilon)=F(1)/\varepsilon$.

**Evidencia:** C12, C13 y C14 salieron APROBADAS (3/3). Las pendientes coinciden con la teoría a $\le0.01$ (C12: 0.780 frente a 0.780;
C14: 1.417 frente a 1.418 con $c=16$). El coeficiente de imagen tiene un sesgo uniforme de $-0.6\,\%$ en los 6 casos. El 95.5 % de la
brecha de C14 está en el 6.2 % del área que rodea las esquinas. Las cotas secantes certificadas de la fuerza contienen el promedio de
Hellmann–Feynman en los 5 intervalos. El notebook se ejecutó de cero con 0 errores, 25 imágenes, 17/21 + 3/3 y **371 s** de 900 s (ejecución final, con el PC sin otra carga).

**Incidencias y desviaciones:**
- D-E12-1: la consola de Windows (cp1252) no codifica "λ"; `validate_apps.py` fuerza UTF-8. La primera medición se perdió al imprimir
  y se repitió idéntica (es determinista).
- D-E12-2: el barrido de discos, que es demostración sin veredicto, pasó de $n=96$ a $n=192$ para estrechar los intervalos (de 10 %
  a 5.7 % con $f=0.7$). No afecta a ningún umbral.
- Con $f\approx0.5$, la fórmula de Rayleigh (citada de memoria) roza la cota inferior certificada. No se saca conclusión hasta
  verificar sus coeficientes.
- **C6 depende de la carga de la máquina.** Una regeneración con el PC cargado (Chrome, Steam) tardó 1112 s, con todas las secciones
  ~3× más lentas, y dio C6 REFUTADA: razón FEM/red $5.9\times10^{-2}>1/20$. Esa ejecución se descartó sin commitearla, como ya se
  hizo en E10. La ejecución limpia final (371 s) da C6 APROBADA con razón $4.8\times10^{-2}$, mucho más cerca del umbral que el
  $1.4\times10^{-2}$ original. Ninguna otra afirmación depende del tiempo de reloj. No se cambió el umbral.

## Tabla final de veredictos (umbrales fijados antes de medir)

| ID | Veredicto | ID | Veredicto | ID | Veredicto |
|---|---|---|---|---|---|
| C1a | APROBADA | C3a | APROBADA | C4e | APROBADA |
| C1b | APROBADA | C3b | **REFUTADA** (no alineada) | C4f | APROBADA |
| C1c | APROBADA (test, $5.6\times10^{-16}$) | C3c | APROBADA | C5a | APROBADA |
| C2a | APROBADA | C3d | **REFUTADA** ($E_x$, $c\ge32$) | C5b | APROBADA |
| C2b | APROBADA | C4a | APROBADA | C6 | APROBADA |
| C2c | **REFUTADA** | C4b | APROBADA | C8′ | APROBADA |
|  |  | C4c | APROBADA | C9 | APROBADA |
|  |  | C4d | **REFUTADA** (dual) | C10 | APROBADA |

(C1c se verifica como test automático y no entra en la tabla del notebook, que lista 21 afirmaciones.)

## Declaración explícita de lo NO verificado

1. **Rigor "hasta cuadratura".** Las cotas son rigurosas solo si las integrales son exactas. $\delta_q$ (dos reglas más un piso de redondeo) es un *estimador* del error de cuadratura, no una cota demostrada. Con interfaz curva discontinua (S4), $\delta_q$ por niveles $\ell,\ell+1$ no es monótono (E1).
2. **$\min_K\varepsilon$** en $\eta_{\rm osc}$ (C10) se toma sobre los puntos de cuadratura, no es el ínfimo exacto.
3. **Compatibilidad de los parches locales** (C10): se cumple a $\sim10^{-12}$; el residuo de divergencia ($\le1.3\times10^{-11}$) no se incorporó a la cota.
4. **Apéndice B** (flujos equilibrados 3D): solo derivación, sin implementar ni verificar.
5. **Referencias** del Apéndice D: citadas de memoria, marcadas "verificar".
6. **Colab:** no se ejecutó en Colab. El tiempo medido corresponde a este contenedor Linux de 2 vCPU con un hilo BLAS.
7. **No reejecutado de v1.0:** A.2 (Ritz de 6000 pasos, ancho 64) y A.5–A.6. C6 se midió con la configuración del plan (1500 pasos, ancho 32).
8. **Ecuaciones de Schwinger:** las formas (11.2)–(11.4) se tomaron del plan y de la propuesta; **no se cotejaron contra el PDF del libro** en esta fase.
9. **Signos de la Sec. 2.3** (dual con fronteras mixtas): verificados numéricamente (S3a, S2), no con CAS. El término de $\Gamma_N$ en $L$ sí se verificó con sympy (1D).

## Pendientes para la Fase A (auditoría, Fable)

- Reimplementar de forma independiente una magnitud clave (sugerencia: $[L,U]$ de S2 no alineado o el $U$ 3D con otro gauge).
- Revisar las cuatro refutaciones y decidir si alguna merece una afirmación reformulada en una v1.1 del plan (p. ej. C2c contra el error *total*, o con $\mathbf D_p$ local). **No** se cambió ningún umbral.
- Revisar D-E5-3 (C4a/C4b con S1a era degenerado; se cambió el problema, no el umbral).
- Verificar en la literatura los coeficientes de Rayleigh para arreglos cuadrados (Perrins–McKenzie–McPhedran) y, con ellos, la
  comparación de la Fig. 19.
- Explicar el sesgo común de $-0.6\,\%$ de C13: repetir con $\sigma$ menor o con $n$ mayor, y añadir un término $d^2$ al ajuste.
