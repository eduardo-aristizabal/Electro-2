# Plan de aplicaciones físicas (C12–C14) — registro previo a la medición

Fecha de registro: 2026-11-30. Este documento fija la física, las referencias teóricas, las mallas y los **umbrales** de tres
afirmaciones nuevas **antes de ejecutar ningún experimento**. Las 21 afirmaciones originales y sus umbrales no se tocan. Las nuevas
se reportan en una tabla aparte ("k/3 aplicaciones"), de modo que el titular "17/21" del plan original no cambia.

Convenciones: unidades gaussianas, $\Omega=[0,1]^2$, magnitudes por unidad de longitud en $z$, `float64`, y
`certified_direct` (resolución con Gauss 6 y certificación con Gauss 12/16, margen $\delta_q$). En todas las afirmaciones,
"contiene" significa contener el intervalo ensanchado por $\delta_q$.

---

## Caso A · Homogenización certificada (C12)

**Física.** Se usa un condensador de placas con $\varphi=0$ en $y=0$, $\varphi=V$ en $y=1$ y laterales Neumann (`capacitor_bc`),
sin carga libre y relleno de un compuesto. Entonces $\mathcal E_*=-\varepsilon_{\rm eff}V^2/8\pi$, y el sándwich da un intervalo
certificado para la permitividad efectiva:
$$\varepsilon_{\rm eff}\in\Big[-\tfrac{8\pi}{V^2}U_h,\ -\tfrac{8\pi}{V^2}L_h\Big].$$

**Wiener = sándwich trivial (teorema; se comprueba como test).** $\varphi=Vy$ es bilineal y admisible en $L$, de donde
$\varepsilon_{\rm eff}\le\langle\varepsilon\rangle$. $\mathbf D=D_0\hat y=\mathrm{rot}(-D_0x)$ es admisible en $U$, porque $\psi$ es
constante en cada lateral Neumann; optimizando $D_0$ se obtiene $\varepsilon_{\rm eff}\ge\langle\varepsilon^{-1}\rangle^{-1}$. Como
ambos campos pertenecen a los espacios discretos, el intervalo FEM está siempre contenido en el de Wiener.

**Referencia exacta: tablero de ajedrez (Keller–Dykhne).** La dualidad $\mathbf D=\mathrm{rot}\,\psi$ transforma el problema
$(\varepsilon,\text{Dirichlet arriba/abajo},\text{Neumann a los lados})$ en $(1/\varepsilon,\text{Dirichlet a los lados},\text{Neumann
arriba/abajo})$. De ahí sale $\varepsilon^{y}_{\rm eff}[\varepsilon]\,\varepsilon^{x}_{\rm eff}[\tilde\varepsilon]=\varepsilon_1\varepsilon_2$,
donde $\tilde\varepsilon$ intercambia las fases. En un tablero $N\times N$ con $N$ par, la rotación de 90° intercambia las fases,
así que $\varepsilon^x_{\rm eff}[\tilde\varepsilon]=\varepsilon^y_{\rm eff}[\varepsilon]$ y, **exactamente y para el tablero finito**,
$$\varepsilon_{\rm eff}=\sqrt{\varepsilon_1\varepsilon_2}.$$

**Singularidad en los cruces.** En cada vértice donde se encuentran cuatro casillas, $\varphi\sim r^{\lambda}$ con
$\lambda_{\rm cb}=\frac4\pi\arctan\sqrt{\varepsilon_{\min}/\varepsilon_{\max}}$ (derivación: modos par e impar respecto a la
diagonal, con continuidad de $\varphi$ y de $\varepsilon\partial_\theta\varphi$). Por eso la brecha converge como $O(h^{2\lambda_{\rm cb}})$.
Los valores son $2\lambda_{\rm cb}=1.567$ para $c=2$, $0.780$ para $c=10$ y $0.254$ para $c=100$.

**Configuración.** $\varepsilon\in\{1,c\}$, con $c\in\{2,10,100\}$, $N\in\{2,4\}$ y $n\in\{32,64,128,256\}$ (múltiplos de $N$,
interfaces alineadas con la malla, sin cut-cells).

| ID | Afirmación | Umbral |
|---|---|---|
| C12a | El intervalo certificado contiene $\sqrt{c}$ | en las 24 configuraciones ($3c\times2N\times4n$) |
| C12b | La anchura relativa converge con el orden de la singularidad de cruce | $N=2$, ajuste en $n=64,128,256$: pendiente en $2\lambda_{\rm cb}(c)\pm0.2$ para $c=2$ y $c=10$ |

**Demostración sin veredicto (figura).** Arreglo cuadrado de $3\times3$ discos con $c=10$ y fracción $f\in[0.05,0.7]$, usando la
interfaz nueva `Circles` (unión de círculos, cut-cells recursivos). Se compara $\varepsilon_{\rm eff}(f)$ certificado con Wiener,
Hashin–Shtrikman 2D, Maxwell-Garnett y la fórmula de Rayleigh para arreglos cuadrados (coeficientes citados de memoria,
**verificar**). Como cada celda tiene simetría especular, el arreglo finito equivale al compuesto periódico infinito.

## Caso B · Carga frente a una interfaz dieléctrica (C13)

**Física.** Una carga lineal $\lambda$ en el medio $\varepsilon_1$, a distancia $d$ de un semiespacio $\varepsilon_2$, tiene una
imagen $\lambda'=\lambda\frac{\varepsilon_1-\varepsilon_2}{\varepsilon_1+\varepsilon_2}$. La fuerza normal (positiva = alejándose
de la interfaz) es
$$F_\perp=\frac{\lambda\lambda'}{\varepsilon_1 d}\,\big(1-e^{-d^2/\sigma^2}\big),$$
donde el factor entre paréntesis es exacto para una gaussiana de anchura $\sigma$ frente a su imagen gaussiana. Si la carga está en
el vacío frente a $\varepsilon$, la fuerza es atractiva: $A=\lambda^2\frac{1-\varepsilon}{1+\varepsilon}$. Si está dentro de
$\varepsilon$ frente al vacío, es repulsiva: $A=\lambda^2\frac{\varepsilon-1}{\varepsilon(\varepsilon+1)}$.

**Fuerza por Hellmann–Feynman respecto a la posición de la carga** (función nueva, con test). Con $\varepsilon$ y $g$ fijos solo
cuenta la dependencia explícita en $\rho$, de modo que $F=-\partial_\xi\mathcal E_*=\int\rho\,\mathbf E_h$, con
$\mathbf E_h=-\nabla\varphi_h$, evaluada con la cuadratura de certificación.

**Paredes.** La caja está conectada a tierra ($\varphi=0$ en $\partial\Omega$), lo que añade imágenes. Para quitar el efecto directo
de las paredes se resta la fuerza en el medio uniforme: $\Delta F=F-F_{\rm unif}(\varepsilon_1)$, donde
$F_{\rm unif}(\varepsilon_1)=F_{\varepsilon=1}/\varepsilon_1$ es exacto por escalamiento, sin resoluciones extra. Lo que queda es
regular cuando $d\to0$, y por eso se ajusta $\Delta F(d)=A\frac{1-e^{-d^2/\sigma^2}}{d}+B+Cd$ y se compara solo el coeficiente
singular $A$, que no depende de las paredes.

**Configuración.** Interfaz en $y=0.5$ (`TwoLayer`, cut-cell recto exacto), $\lambda=1$, $\sigma=0.02$, carga en $x=0.5$,
$d\in\{0.06,0.08,0.10,0.12,0.15,0.20\}$ ($d\ge3\sigma$), $\varepsilon\in\{2,4,10\}$, las dos configuraciones (vacío→medio y
medio→vacío) y $n=192$. Solo se resuelve el primal para la fuerza; la banda de energía certificada se calcula para la figura con
$\varepsilon=4$.

| ID | Afirmación | Umbral |
|---|---|---|
| C13a | El coeficiente singular $A$ coincide con la teoría de imágenes | $\lvert A_{\rm fit}-A_{\rm th}\rvert\le0.05\,\lvert A_{\rm th}\rvert$ en los 6 casos ($3\varepsilon\times2$ configuraciones) |
| C13b | Ley de refracción: $\tan\theta_1/\tan\theta_2=\varepsilon_1/\varepsilon_2$ en la interfaz | mediana del error relativo $\le0.05$ en los puntos medios de las aristas de la interfaz con $\lvert x-0.5\rvert\ge0.05$ ($\varepsilon=4$, $d=0.10$) |

**Figuras.**
- Mapa de $\varphi$ y líneas de $\mathbf E$ refractadas.
- $\Delta F(d)$ con la curva $A/d$.
- Banda certificada de la energía y cotas secantes certificadas de la fuerza,
  $\frac{L(d_k)-U(d_{k+1})}{\Delta d}\le-\frac{\Delta W}{\Delta d}\le\frac{U(d_k)-L(d_{k+1})}{\Delta d}$.

## Caso C · Singularidades de esquina (C14)

**Física.** Una inclusión cuadrada $[0.25,0.75]^2$ con $\varepsilon=c$ en el vacío, dentro de un campo uniforme
$\mathbf E_0=E_0\hat x$, se impone con Dirichlet $g=-E_0x$ en $\partial\Omega$. Como $g$ es bilineal, la traza es exacta. En cada
esquina (ángulo interior $\pi/2$) se cumple $\varphi\sim r^{\lambda}f(\theta)$. El campo uniforme excita el modo par respecto a la
bisectriz, cuyo exponente es la menor raíz en $(2/3,1)$ de
$$c\,\tan\frac{\lambda\pi}{4}+\tan\frac{3\lambda\pi}{4}=0 .$$
Las raíces se calcularon con `brentq`, con residuo $\le10^{-10}$:

| $c$ | 4 | 16 | 100 | $\infty$ |
|---|---|---|---|---|
| $2\lambda(c)$ | 1.612 | 1.418 | 1.348 | 4/3 (esquina conductora de $3\pi/2$) |

La brecha converge como $O(h^{2\lambda(c)})$. El orden 2 de C1b solo se recupera con $\varepsilon$ suave. Con $c=1$, $\varphi=-E_0x$
es exacta en $V_h$ y la brecha queda en el nivel del redondeo.

**Configuración.** $c\in\{1,4,16,100\}$, $n\in\{16,32,64,128,256\}$ (múltiplos de 4, interfaz alineada, sin cut-cells).

| ID | Afirmación | Umbral |
|---|---|---|
| C14a | El orden de la brecha sigue el exponente de Meixner | pendiente (ajuste en $n=64,128,256$) en $2\lambda(c)\pm0.15$ para $c\in\{4,16,100\}$ |
| C14b | Control: con $c=1$ la solución es exacta | $U-L\le10^{-10}\max(1,\lvert U\rvert)$ en todo $n$ |

**Figuras.**
- Mapa logarítmico de $|\mathbf E|$ con las esquinas "calientes".
- Indicador local de la brecha concentrado en las esquinas.
- Pendiente medida frente a la curva $2\lambda(c)$.
- Polarizabilidad certificada del cuadrado frente a la de un disco de la misma área (sin veredicto).

---

## Implementación prevista

| Módulo | Cambio |
|---|---|
| `problems/dielectrics.py` | `Checkerboard(N, eps_a, eps_b)`, `SquareInclusion(c, x0, x1, y0, y1)`, `DiskArray(c, centers, r)` |
| `quadrature/cutcell.py` | `Circles`: unión de círculos (reusa la subdivisión recursiva) |
| `problems/cases.py` | `checkerboard`, `disk_array`, `image_charge(eps, d, side)`, `square_inclusion(c)`, `uniform_field_bc` |
| `fem/forces.py` | `charge_force`: $\int\rho\,\mathbf E_h$ |
| `theory.py` (nuevo) | `lambda_corner`, `lambda_checkerboard`, `wiener`, `hashin_shtrikman_2d`, `maxwell_garnett`, `image_coefficient` |
| `benchmark/claims_apps.py` | `c12`, `c13`, `c14` → `Verdict` |
| `viz/figures.py` | figuras 17–22 con la paleta validada |
| `tests/test_e10_applications.py` | Wiener ⊇ FEM (teorema), raíces de $\lambda$, `charge_force` contra la diferencia finita de $L_h$, `Circles` frente a `Circle`, invariancia de escala $F_{\rm unif}(\varepsilon)=F_1/\varepsilon$ |
| `notebook/body.py` | nueva sección "Aplicaciones físicas", después de §10, y tabla de veredictos aparte |

**Presupuesto de tiempo:** ≤ 90 s por caso; el notebook completo debe seguir ≤ 900 s. Si se excede, se reducen las mallas y se
documenta como desviación en `INFORME_EJECUCION.md`. Los umbrales no cambian.
