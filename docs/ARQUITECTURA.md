# Arquitectura de `vsandwich` v2

Este documento es la especificación técnica condensada del proyecto. Las derivaciones completas están en el notebook (§1, §8, §10) y el
historial de decisiones en `INFORME_EJECUCION.md`.

## 1. Matemática que implementa el código

| Objeto | Fórmula | Módulo |
|---|---|---|
| Cota inferior | $L[\varphi]=\int[\rho\varphi-\varepsilon\lvert\nabla\varphi\rvert^2/8\pi]-\frac1{4\pi}\int_{\Gamma_N}\sigma_b\varphi$, con $\varphi\rvert_{\Gamma_D}=g$ | `fem/primal.py`, `fem/certify.py` |
| Cota superior | $U[\mathbf D]=\int D^2/8\pi\varepsilon+\frac1{4\pi}\int_{\Gamma_D}g\,\mathbf D\cdot\mathbf n$, con $\nabla\cdot\mathbf D=4\pi\rho$ | `fem/dual_stream.py` |
| Identidad | $U-L=\frac1{8\pi}\int\lvert\mathbf D+\varepsilon\nabla\varphi\rvert^2/\varepsilon$ | `fem/certify.py::gap_value` |
| Dual 2D | $\mathbf D_h=\mathbf D_p+\mathrm{rot}\,\psi_h$, $K'\psi=-(f+\ell)$; $\psi$ constante en cada componente de $\Gamma_N$ (dof maestro) | `fem/dual_stream.py` |
| Dual 3D | $\mathbf D_h=\mathbf D_p+\nabla\times\mathbf A_h$ (Nédélec); gauges árbol–coárbol y singular | `fem/nedelec3d.py`, `fem/dual_vector.py` |
| Fuerza | $F_\xi=+\frac1{8\pi}\int E^2\partial_\xi\varepsilon$; traslación rígida: $\mathbf F=-\frac1{8\pi}\int E^2\nabla\varepsilon$ | `fem/forces.py` |
| Flujos equilibrados | $W-L\le(\eta_F+\eta_{\rm osc})^2/8\pi$ (Prager–Synge + Payne–Weinberger) | `fem/equilibrated.py` |
| Permitividad efectiva | $\varepsilon_{\rm eff}\in[-8\pi U/V^2,-8\pi L/V^2]$ en el condensador unidad (C12) | `problems/cases.py::eps_eff_interval` |
| Fuerza sobre la carga | $\mathbf F=\int\rho\,\mathbf E_h$ (Hellmann–Feynman en la posición de $\rho$, C13) | `fem/forces.py::charge_force` |
| Magnético | $-E_{\rm mag}[A_h]\le W_{\rm mag}\le\int\mathbf B_h\cdot\mathbf H_h/8\pi$ ($\varepsilon\leftrightarrow1/\mu$, $\mathbf D\leftrightarrow(H_y,-H_x)$) | `magnetostatics.py` |

Convenciones: unidades gaussianas; $\mathrm{rot}\,\psi=(\partial_y\psi,-\partial_x\psi)$; $\mathbf n$ exterior; $\boldsymbol\tau$ antihoraria;
malla $n\times n$, nodo $(i,j)\mapsto i(n+1)+j$, elemento $e=in+j$; `float64` siempre.

## 2. Capas del paquete

```
vsandwich/
  units.py                 constantes y tabla gaussiano -> SI
  theory.py                referencias analíticas de C12–C14 (Wiener, HS, MG, Rayleigh, Meixner, imágenes)
  _jax.py                  activa JAX en x64 (solo lo importan neural/ y quadrature/stratified)
  problems/                QUÉ se resuelve (datos inmutables)
    charges.py             Charge / Charge3D: density, particular_flux (D_p local, NumPy o jax.numpy vía xp), total
    dielectrics.py         Dielectric: __call__(x, y, xp), interface(); SmoothSlab expone d_dx
    boundary.py            BoundaryConditions lado a lado (Dirichlet g / Neumann homogéneo)
    problem.py, cases.py   Problem, Problem3D; casos PB, S1a, S1b, S2, S3a, S3b, S4, C10, 3D-a, 3D-b
  quadrature/              CÓMO se integra
    gauss.py               Quadrature2D = bloques (tensoriales o por subcelda); build_quadrature crea arrays nuevos
    cutcell.py             HorizontalLine (partición exacta), Circle y Circles (subdivisión recursiva vectorizada)
    stratified.py          puntos estratificados remuestreados (JAX)
  fem/                     discretización y certificación
    mesh2d.py, assemble2d.py   un único ensamblador ∫ c ∇N_a·∇N_b parametrizado por c
    primal.py, dual_stream.py  sistemas lineales (LinearSystem)
    certify.py             Bounds, CertQuadrature, bounds(), certify(trazas), corrección de traza R2
    forces.py (HF sobre el dieléctrico y sobre la carga), equilibrated.py, mesh3d.py, nedelec3d.py, dual_vector.py
  solvers/                 resolver (NUNCA calculan cotas)
    base.py                LinearSystem, Budget, Trace (inmutables), Solver (Protocol)
    cg.py, precond.py, stationary.py, annealing.py, direct.py
  neural/                  Ritz neuronal: models (MLP, jvp en lote), functionals, training (vmap + lax.scan)
  magnetostatics.py        dualidad magnética reutilizando el código eléctrico
  benchmark/               medida de afirmaciones: runner, fits, metrics (Verdict), claims_*.py (claims_apps: C12–C14), adversary
  viz/                     style (paleta validada claro/oscuro), figures (1–16), figures_apps (17–23)
```

Reglas de diseño:

1. Todo es `@dataclass(frozen=True)` y las funciones son puras, sin estado global.
2. **Certificar es posprocesado.** Un solver devuelve una `Trace` y `certify()` calcula las cotas con cuadratura independiente.
3. Hay una sola implementación de $\mathbf D_p$ para el FEM y para la red.
4. Las afirmaciones se miden en `benchmark/claims_*.py`; los scripts y el notebook solo las llaman y las presentan.

## 3. Sistema lineal unificado

Todo sistema (primal o dual) es la condición de estacionariedad de $J(x)=c_0+\frac{s}{8\pi}(2b^\top x-x^\top Kx)$, con $s=+1$ para el primal (máximo) y
$s=-1$ para el dual (mínimo). Con el residuo $r=b-Kx$, $J=c_0+\frac{s}{8\pi}(b^\top x+r^\top x)$ en $O(N)$. El campo nodal completo es
`lift + prolong @ x` (la prolongación codifica Dirichlet, dofs maestros y gauge).

## 4. Certificación

- **Resolver:** Gauss 6 (celdas cortadas: nivel 3).
- **Certificar:** Gauss 12 y 16 (niveles 6 y 7); aristas 16 y 24.
- **Margen:** $\delta_q=\lvert$diferencia$\rvert+64u\sum\lvert w_if_i\rvert$ y $L-\delta_q^L\le\mathcal E_*\le U+\delta_q^U$.
- **Dato de Dirichlet no bilineal:** $\tilde\varphi=\varphi_h+\mathcal R_h(g-I_hg)$ con traza exacta; se reporta $\delta_g$.

## 5. Desviaciones respecto al plan original (resumen; detalle en el informe)

| ID | Desviación |
|---|---|
| R1 | Signo corregido en la expresión intermedia de la fuerza |
| R2–R5 | Corrección de traza, trial de caídas iguales, geometría de S3b y nombres `g_dir`/`f_dual` |
| D-E3-1 | Piso de redondeo en $\delta_q$ |
| D-E5-1 | Gauss–Seidel multicolor (el estencil Q1 es de 9 puntos) |
| D-E5-3 | C4a/C4b con las cargas de PB (S1a era degenerado) |
| D-E7-1 | Isomorfismo magnético con $\mathbf H$ cuando $\mu\ne1$ |
| D-E10-1 | El paquete se incrusta en el notebook con celdas `_w(ruta, texto)` |

## 6. Pendientes / extensiones

- **Fase A (auditoría):** reimplementar de forma independiente una magnitud clave y revisar las 4 refutaciones.
- **C11, núcleo no local** (pendiente de la ecuación del proyecto integro-diferencial): $\mathbf D=\int K\mathbf E'$ con $K\succ0$;
  sándwich con $\langle\mathbf D+K\nabla\varphi,K^{-1}(\cdot)\rangle$.
- Amortización sobre familias de $\varepsilon$, refinamiento adaptativo guiado por el indicador, y diseño inverso con Hellmann–Feynman.
