# Afirmaciones, umbrales y veredictos

Tabla generada a partir de las salidas del notebook ejecutado (`notebook/sandwich_variacional.ipynb`). Los umbrales se fijaron
en `PLAN_EJECUCION.md` **antes de medir** y no se modificaron. C1c (regresión contra v1.0) se verifica como test automático
(`tests/test_e3_dual_certify.py::test_c1c_regression_against_v1`, diferencia ≤ 5.6e-16).

| ID | Afirmación | Veredicto | Medida | Umbral |
|---|---|---|---|---|
| C1a | L_h ≤ E* ≤ U_h para cualquier φ_h, ψ_h | APROBADA | violaciones 0 de 1204 comprobaciones (600 pares aleatorios, n=[8, 16, 32]; ataque adversario 500 pasos) | 0 violaciones de L - dq <= U_256 y U + dq >= L_256 |
| C2a | Identidad de la brecha | APROBADA | error relativo máx 8.7e-16 (15 pares: óptimos, iterados de CG, aleatorios; PB, S1b, S2, S3a, S4) | <= 1e-10 max(1, /U/) con la misma cuadratura |
| C1b | Brecha O(h²) con ε suave; intervalos anidados | APROBADA | pendiente 1.997 [1.995, 1.999]; anidados=True | pendiente en [1.8, 2.2] e intervalos anidados |
| C2b | Descomposición (W−L)+(U−W)=U−L | APROBADA | S1a: W-L=1.577e-04, U-W=7.883e-04, err=0.0e+00; S1b: W-L=1.577e-04, U-W=1.137e-03, err=0.0e+00 | suma exacta a 1e-12; ambas >= -dq |
| C2c | El integrando es un indicador local del error primal | **REFUTADA** | Spearman=-0.370; eficacia (U-L)/(W-L)=8.211 | Spearman >= 0.8; eficacia en [1, 4] |
| C3a | Orden 2 (manufacturadas) | APROBADA | S1a: /e/_inf 2.002 [2.000, 2.004], W-L 1.999 [1.998, 2.000]; S1b: /e/_inf 2.001 [1.999, 2.003], W-L 1.998 [1.996, 2.000] | pendientes en [1.8, 2.2] |
| C3b | Dos capas: D_n continuo es natural; energía analítica | **REFUTADA** | alineado: U-L=0.0e+00, salto=2.4e-14, /trial-fórmula/=2.1e-17; no alineado: contiene E* en 4/4, pendiente del salto 0.000 [nan, nan] | alineado: U-L<=1e-10, salto<=1e-10, trial a 1e-10; no alineado: contiene E*, pendiente del salto >= 0.8 |
| C3c | Losa: F = ½V² dC/dx = −(1/8π)∫E²∇ε | APROBADA | S3a: discrepancia relativa máx 1.4e-15 (F=0.119366); S3b: /DF-HF//HF=7.37e-06, F_HF=0.03540 | S3a: tres vías a 1e-6 relativo; S3b (n=128): <= 2 %, F > 0 |
| C3d | Cilindro: E_in = 2E₀/(ε+1) | **REFUTADA** | c=2: err E_x=0.17%, pendiente 0.902 [0.710, 1.094]; c=8: err E_x=1.18%, pendiente 1.004 [0.830, 1.178]; c=32: err E_x=2.17%, pendiente 1.096 [0.878, 1.314]; c=128: err E_x=2.77%, pendiente 1.154 [0.887, 1.421]; contiene E* siempre: True | err E_x <= 2 % a n=128 para todo c; bracket contiene E*; pendiente de la brecha en [0.8, 1.3] |
| C4a | CG ~ n | APROBADA | iteraciones [33, 66, 133, 269, 545]; pendiente 1.012 [1.005, 1.019] | pendiente en [0.9, 1.1] |
| C4b | Gauss–Seidel ~ n² | APROBADA | barridos [274, 1092, 4366]; pendiente 1.997 [1.980, 2.014] | pendiente en [1.8, 2.2] |
| C4c | Recocido no competitivo | APROBADA | a 5000 barridos: SA mediana 2.31e-07 vs CG 8.36e-16 (razón 2.8e+08) | SA >= 1e3 x CG (mediana) a 5000 barridos |
| C4d | Escalado con el contraste (√c sin precondicionar) | **REFUTADA** | CG-primal: 0.435 [0.419, 0.451]; PCG-J-primal: -0.005 [-0.017, 0.007]; CG-dual: 0.286 [0.188, 0.384]; PCG-J-dual: 0.000 [-0.007, 0.007] | CG: exponente en [0.35, 0.65]; PCG-Jacobi: exponente <= 0.30 |
| C4e | Cotas por iteración y tiempo hasta el certificado | APROBADA | c=5: CG k(3)=76 vs k(rtol)=339, monótonas=True; c=50: CG k(3)=203 vs k(rtol)=796, monótonas=True | CG: L_k no decreciente y U_k no creciente (1e-12); k(tau=3) <= 0.75 k(rtol=1e-8) |
| C4f | CG propio correcto | APROBADA | vs directo 2.3e-11, vs SciPy 0.0e+00; iteraciones 370 vs 370 | <= 1e-7; iteraciones ± 2 |
| C5a | Nodos fijos son explotables | APROBADA | semillas con explotación: 5/5; U_train=[0.0038, 0.0148, 0.023, 0.0095, 0.0032], U_160=[10.3675, 5.6357, 8.0391, 8.5887, 4.5818] | >= 4/5 semillas con U_train < L_256 y U_indep - U_train > 10 (U_256 - L_256) |
| C5b | Remuestreo + evaluación independiente lo resuelve | APROBADA | U_160>=L_256: 5/5; /U_160-U_240//U máx 1.4e-10; /media(U_train,100)-U_160//U máx 0.03% | 5/5: U_indep >= L_256; /U_160-U_240/ <= 1e-6/U/; /media U_train - U_indep/ <= 1 % |
| C6 | Ritz neuronal certificado vs FEM | APROBADA | válidas 5/5; brecha relativa mediana 3.51e-03; red 12.3 s/semilla vs FEM n=48 0.169 s (razón 1.4e-02) | validez 5/5; brecha relativa mediana <= 2e-2; FEM <= 1/20 del tiempo |
| C8' | Dualidad magnética (extremos invertidos) | APROBADA | W_mag en [1.443218, 1.443664] (n=128); isomorfismo 0.0e+00; identidad 3.9e-16; pendiente 1.994 [1.985, 2.003] | -E[A_h] <= W <= int B_h^2/8pi; E[A_h] = -L a 1e-12; identidad a 1e-10; pendiente en [1.8, 2.2] |
| C9 | Sándwich 3D con potencial vector | APROBADA | div máx 3.3e-10; 3D-a contiene 3pi/64: True, pendiente 1.971 [1.943, 1.999]; violaciones 0/200; gauge 2.1e-16 | div <= 1e-9 por celda; L <= 3pi/64 <= U; pendiente en [1.7, 2.3]; 0 violaciones; gauge <= 1e-8 |
| C10 | Flujos equilibrados dan cota superior | APROBADA | div máx 1.3e-11; U_eq >= W en 6/6; índices global/local en [2.13, 2.63] (función de corriente: 6.00–6.20) | //div sigma - Pi0 f//_inf <= 1e-10; U_eq >= W; índice en [1, 4] |

**17/21 aprobadas.** Las refutaciones se discuten en el notebook (§3, §4, §5, §12) y en `INFORME_EJECUCION.md`.

## Aplicaciones físicas (C12–C14)

Registradas en `docs/PLAN_APLICACIONES.md` (commit `555c241`) **antes de medir**, y reportadas aparte para no alterar el titular
del plan original. Medidas de `results/apps.json` y de la §11 del notebook.

| ID | Afirmación | Veredicto | Medida | Umbral |
|---|---|---|---|---|
| C12 | Tablero: el intervalo de $\varepsilon_{\rm eff}$ contiene $\sqrt{\varepsilon_1\varepsilon_2}$ y converge con el orden del cruce | APROBADA | contiene $\sqrt c$ en 24/24; $c=2$: pendiente 1.564 [1.556, 1.571] vs $2\lambda_{\rm cb}=1.567$; $c=10$: 0.780 [0.780, 0.780] vs 0.780 | contiene $\sqrt c$ en las 24 configuraciones; $N=2$, $n=64$–256: pendiente en $2\lambda_{\rm cb}(c)\pm0.2$ ($c=2,10$) |
| C13 | Carga frente a interfaz: coeficiente de imagen $A$ y ley de refracción | APROBADA | $A$ dentro de 0.6 % de la teoría en los 6 casos ($\varepsilon=2,4,10$; vacío→medio y medio→vacío); refracción: mediana 3.14 % | $\lvert A_{\rm fit}-A_{\rm th}\rvert\le5\,\%$ en los 6 casos; mediana $\le5\,\%$ ($\varepsilon=4$, $d=0.10$) |
| C14 | Esquinas: la brecha converge como $h^{2\lambda(c)}$ (Meixner); $c=1$ exacto | APROBADA | $c=4$: 1.604 vs 1.612; $c=16$: 1.417 vs 1.418; $c=100$: 1.347 vs 1.348; $c=1$: brecha máx $6.9\times10^{-18}$ | $n=64$–256: pendiente en $2\lambda(c)\pm0.15$; $c=1$: $U-L\le10^{-10}\max(1,\lvert U\rvert)$ |

**3/3 aplicaciones aprobadas.** El sesgo de $-0.6\,\%$ en $A$ es idéntico en los seis casos de C13, lo que apunta a una causa
común (discretización de la gaussiana o el término $d^2$ que no recoge el ajuste), no a la física del dieléctrico.
