# %%
sys.path.insert(0, str(PKG_ROOT))
for _m in [m for m in sys.modules if m == "vsandwich" or m.startswith("vsandwich.")]:
    del sys.modules[_m]
import vsandwich
assert Path(vsandwich.__file__).resolve().is_relative_to(PKG_ROOT), vsandwich.__file__
from vsandwich.viz import style, figures as FIG
from vsandwich.benchmark.metrics import VerdictLog
from vsandwich.problems import cases

style.apply()
LOG = VerdictLog()


def record(v):
    """'assert suave': registra el veredicto y NO aborta la ejecución."""
    global LOG
    LOG = LOG.add(v)
    print(f"{v.id}: {v.label}\n  medida : {v.measure}\n  umbral : {v.threshold}")


print("vsandwich", vsandwich.__version__, "desde", vsandwich.__file__)

# %% [markdown]
# ## §0 · Resumen
#
# **Qué se demuestra.** El funcional de Schwinger con dos campos (Cap. 11) se restringe de dos formas. Imponer
# $\mathbf D=-\varepsilon\nabla\varphi$ da un **máximo** (cota inferior $L$) e imponer $\nabla\cdot\mathbf D=4\pi\rho$ da un
# **mínimo** (cota superior $U$). La brecha $U-L$ es un **certificado de error que no depende del solver**: vale para
# cualquier par de campos de prueba, sea de un CG en la iteración 7, de un recocido o de una red neuronal. El
# notebook (i) deriva el teorema, (ii) lo discretiza y certifica con cuadratura independiente, (iii) lo valida con
# física con solución conocida, (iv) compara solvers por *tiempo hasta el certificado*, (v) muestra cómo una red
# "explota" una cuadratura fija y cómo evitarlo, (vi) lo extiende al caso magnético, a 3D y a flujos equilibrados, y
# (vii) lo aplica a tres problemas de física: homogenización de compuestos, cargas frente a dieléctricos y esquinas.
#
# **Convenciones (gaussianas).** $\nabla\cdot\mathbf D=4\pi\rho$, $\mathbf D=\varepsilon\mathbf E$, $\mathbf E=-\nabla\varphi$. En 2D,
# $\Omega=[0,1]^2$ (cm); $\rho$ es carga por unidad de área y longitud en $z$; energías en erg/cm, fuerzas en dyn/cm.
# $\mathrm{rot}\,\psi=(\partial_y\psi,-\partial_x\psi)$; $\mathbf n$ es la normal exterior y $\boldsymbol\tau$ la tangente antihoraria.
# Malla uniforme $n\times n$, $h=1/n$. Todo en `float64`.
#
# | ID | Afirmación | § |
# |---|---|---|
# | C1a–C1c | validez, orden y regresión del sándwich | 2–3 |
# | C2a–C2c | identidad de la brecha, descomposición, indicador local | 2–3 |
# | C3a–C3d | física: manufacturadas, dos capas, losa, cilindro | 4 |
# | C4a–C4f | solvers y tiempo hasta el certificado | 5 |
# | C5a–C5b, C6 | cuadratura explotable; Ritz neuronal certificado | 6–7 |
# | C8′, C9, C10 | dualidad magnética, 3D, flujos equilibrados | 8–10 |
# | C12–C14 | aplicaciones: tablero (Keller–Dykhne), imágenes, esquinas (Meixner) · registradas aparte | 11 |

# %%
with section("§0"):
    FIG.diagram_logic(); plt.show()

# %% [markdown]
# ## §1 · Fundamentos
#
# ### Postulados
#
# **P1 (funcional).** Para $\varphi$ con $\varphi|_{\Gamma_D}=g$ y $\mathbf D$ arbitrario,
# $$\mathcal E[\varphi,\mathbf D]=\int_\Omega\Big[\rho\varphi+\frac1{4\pi}\Big(\mathbf D\cdot\nabla\varphi+\frac{D^2}{2\varepsilon}\Big)\Big]d\mathbf r-\frac1{4\pi}\int_{\Gamma_N}\sigma_b\,\varphi\,ds .$$
# Con $\varepsilon=1$, $\mathbf D=\mathbf E$ y $\partial\Omega=\Gamma_D$ es la ec. (11.2) de Schwinger.
#
# **P2.** $0<\varepsilon_{\min}\le\varepsilon(\mathbf r)\le\varepsilon_{\max}$ (medible y acotada).
#
# **P3 (frontera).** $\partial\Omega=\Gamma_D\cup\Gamma_N$; dato de Dirichlet $g$ en $\Gamma_D$ y de Neumann
# $\mathbf D\cdot\mathbf n=\sigma_b$ en $\Gamma_N$.

# %%
FIG.diagram_functional(); plt.show()

# %% [markdown]
# ### Lema 1 (estacionariedad ⇒ ecuaciones de campo)
#
# *Trasfondo:* las ecuaciones de Maxwell de la electrostática son las de Euler–Lagrange de $\mathcal E$.
#
# 1. Variación en $\varphi$ con $\delta\varphi|_{\Gamma_D}=0$ (lo que se impone en el espacio de prueba no se varía):
#    $\delta_\varphi\mathcal E=\int\rho\,\delta\varphi+\frac1{4\pi}\int\mathbf D\cdot\nabla\delta\varphi-\frac1{4\pi}\int_{\Gamma_N}\sigma_b\delta\varphi$.
# 2. Integración por partes, $\int\mathbf D\cdot\nabla\delta\varphi=\oint\delta\varphi\,\mathbf D\cdot\mathbf n-\int\delta\varphi\,\nabla\cdot\mathbf D$, y
#    $\delta\varphi=0$ en $\Gamma_D$:
#    $$\delta_\varphi\mathcal E=\int\delta\varphi\Big(\rho-\frac{\nabla\cdot\mathbf D}{4\pi}\Big)+\frac1{4\pi}\int_{\Gamma_N}\delta\varphi\,(\mathbf D\cdot\mathbf n-\sigma_b).$$
# 3. Como $\delta\varphi$ es arbitrario en $\Omega$ y en $\Gamma_N$: $\nabla\cdot\mathbf D=4\pi\rho$ y $\mathbf D\cdot\mathbf n=\sigma_b$ en $\Gamma_N$ (**natural**).
# 4. Variación en $\mathbf D$: $\delta_{\mathbf D}\mathcal E=\frac1{4\pi}\int\delta\mathbf D\cdot(\nabla\varphi+\mathbf D/\varepsilon)$ ⇒ $\mathbf D=-\varepsilon\nabla\varphi$.
#
# $$\boxed{\nabla\cdot\mathbf D=4\pi\rho,\qquad \mathbf D=-\varepsilon\nabla\varphi,\qquad \mathbf D\cdot\mathbf n|_{\Gamma_N}=\sigma_b}$$
#
# *Verificación:* el signo del término de $\Gamma_N$ se comprobó con sympy en un modelo 1D (revisión previa del
# informe): con el signo opuesto, $\varphi^*$ deja de ser estacionario ($dL/dt=\sigma_b/2\pi\neq0$).
#
# ### Lema 2 (restricción 1 ⇒ máximo)
#
# 1. Con $\mathbf D=-\varepsilon\nabla\varphi$: $\mathbf D\cdot\nabla\varphi+\frac{D^2}{2\varepsilon}=-\varepsilon|\nabla\varphi|^2+\frac{\varepsilon}2|\nabla\varphi|^2=-\frac\varepsilon2|\nabla\varphi|^2$, luego
#    $$L[\varphi]=\int\Big[\rho\varphi-\frac{\varepsilon|\nabla\varphi|^2}{8\pi}\Big]-\frac1{4\pi}\int_{\Gamma_N}\sigma_b\varphi .$$
# 2. Sea $\varphi=\varphi^*+\eta$, con $\eta|_{\Gamma_D}=0$. Desarrollando el cuadrado:
#    $L[\varphi^*+\eta]-L[\varphi^*]=\int\rho\eta-\frac1{4\pi}\int\varepsilon\nabla\varphi^*\cdot\nabla\eta-\frac1{4\pi}\int_{\Gamma_N}\sigma_b\eta-\int\frac{\varepsilon|\nabla\eta|^2}{8\pi}$.
# 3. Con $-\varepsilon\nabla\varphi^*=\mathbf D^*$ y el paso 2 del Lema 1, los tres primeros términos suman
#    $\int\eta(\rho-\nabla\cdot\mathbf D^*/4\pi)+\frac1{4\pi}\int_{\Gamma_N}\eta(\mathbf D^*\cdot\mathbf n-\sigma_b)=0$.
# 4. $$\boxed{L[\varphi^*+\eta]=L[\varphi^*]-\frac1{8\pi}\int\varepsilon|\nabla\eta|^2\le L[\varphi^*]}$$
#    Es la igualdad **exacta**, no una aproximación de segundo orden, porque $L$ es cuadrático.
#
# ### Lema 3 (restricción 2 ⇒ mínimo)
#
# 1. Con $\nabla\cdot\mathbf D=4\pi\rho$ y $\mathbf D\cdot\mathbf n=\sigma_b$ en $\Gamma_N$, el término de acoplamiento se integra por partes:
#    $\int\mathbf D\cdot\nabla\varphi=\int_{\Gamma_D}g\,\mathbf D\cdot\mathbf n+\int_{\Gamma_N}\sigma_b\varphi-4\pi\int\rho\varphi$, y $\varphi$ desaparece:
#    $$U[\mathbf D]=\int\frac{D^2}{8\pi\varepsilon}+\frac1{4\pi}\int_{\Gamma_D}g\,\mathbf D\cdot\mathbf n .$$
# 2. Variaciones admisibles: $\mathbf D=\mathbf D^*+\boldsymbol\delta$ con $\nabla\cdot\boldsymbol\delta=0$ y $\boldsymbol\delta\cdot\mathbf n|_{\Gamma_N}=0$ (en 2D,
#    $\boldsymbol\delta=\mathrm{rot}\,\chi$; en 3D, $\boldsymbol\delta=\nabla\times\mathbf a$).
# 3. $U[\mathbf D^*+\boldsymbol\delta]-U[\mathbf D^*]=\frac1{4\pi}\int\frac{\mathbf D^*\cdot\boldsymbol\delta}{\varepsilon}+\int\frac{\delta^2}{8\pi\varepsilon}+\frac1{4\pi}\int_{\Gamma_D}g\,\boldsymbol\delta\cdot\mathbf n$.
#    Con $\mathbf D^*/\varepsilon=-\nabla\varphi^*$: $\frac1{4\pi}\int-\nabla\varphi^*\cdot\boldsymbol\delta=-\frac1{4\pi}\oint\varphi^*\boldsymbol\delta\cdot\mathbf n=-\frac1{4\pi}\int_{\Gamma_D}g\,\boldsymbol\delta\cdot\mathbf n$,
#    que cancela el término de frontera.
# 4. $$\boxed{U[\mathbf D^*+\boldsymbol\delta]=U[\mathbf D^*]+\frac1{8\pi}\int\frac{\delta^2}{\varepsilon}\ge U[\mathbf D^*]}$$
#
# ### Teorema (sándwich e identidad de la brecha)
#
# Para todo $\varphi$ con $\varphi|_{\Gamma_D}=g$ y todo $\mathbf D$ con $\nabla\cdot\mathbf D=4\pi\rho$, $\mathbf D\cdot\mathbf n|_{\Gamma_N}=\sigma_b$:
# $$\boxed{L[\varphi]\le\mathcal E_*\le U[\mathbf D],\qquad U[\mathbf D]-L[\varphi]=\frac1{8\pi}\int_\Omega\frac{|\mathbf D+\varepsilon\nabla\varphi|^2}{\varepsilon}.}$$
#
# *Demostración.* (a) $L[\varphi^*]=U[\mathbf D^*]$: por Green, $\int\varepsilon|\nabla\varphi^*|^2=4\pi\int\rho\varphi^*-\oint\varphi^*\mathbf D^*\cdot\mathbf n$; al sustituir en
# $L[\varphi^*]$ se obtiene $\int\frac{\varepsilon|\nabla\varphi^*|^2}{8\pi}+\frac1{4\pi}\int_{\Gamma_D}g\,\mathbf D^*\cdot\mathbf n=U[\mathbf D^*]=:\mathcal E_*$. (b) Las desigualdades son
# los Lemas 2 y 3. (c) Identidad: al desarrollar
# $\frac1{8\pi}\int\big[\frac{D^2}\varepsilon+2\mathbf D\cdot\nabla\varphi+\varepsilon|\nabla\varphi|^2\big]$ con el paso 1 del Lema 3 para $\int\mathbf D\cdot\nabla\varphi$ quedan
# exactamente los términos de $U-L$, incluidos los de frontera ($\int_{\Gamma_D}g\mathbf D\cdot\mathbf n$ y $\int_{\Gamma_N}\sigma_b\varphi$). $\square$
#
# Es el **hipercírculo de Prager–Synge** (1947): $\mathbf D^*$ equidista de $\mathbf D$ y de $-\varepsilon\nabla\varphi$ en la norma $\varepsilon^{-1}$.
#
# ### Corolarios
#
# 1. **Error certificado.** $\frac1{8\pi}\|\varphi^*-\varphi\|_\varepsilon^2=\mathcal E_*-L\le U-L$ y $\frac1{8\pi}\|\mathbf D-\mathbf D^*\|_{\varepsilon^{-1}}^2=U-\mathcal E_*\le U-L$,
#    sin conocer la solución.
# 2. **Indicador local.** El integrando $|\mathbf D+\varepsilon\nabla\varphi|^2/8\pi\varepsilon$, sumado por celda, reparte la brecha en el espacio.
# 3. **Esencial vs natural.** Lo impuesto en el espacio de prueba es esencial ($\varphi|_{\Gamma_D}$ en $L$; $\nabla\cdot\mathbf D=4\pi\rho$ y
#    $\mathbf D\cdot\mathbf n|_{\Gamma_N}$ en $U$). Lo que sale de anular el término de superficie es natural: la continuidad de $D_n$
#    entre medios en $L$ y la de $E_t$ en $U$.
# 4. **Hellmann–Feynman y fuerza.** Si $\varepsilon$ depende de un parámetro geométrico $\xi$, como $(\varphi^*,\mathbf D^*)$ es
#    estacionario solo cuenta la dependencia explícita: $\partial_\xi\mathcal E_*=-\frac1{8\pi}\int E^2\partial_\xi\varepsilon$, de modo que
#    $$F_\xi=-\partial_\xi\mathcal E_*=+\frac1{8\pi}\int E^2\,\partial_\xi\varepsilon .$$
#    Para una traslación rígida, $\partial_\xi\varepsilon=-\partial_x\varepsilon$ y $\mathbf F=-\frac1{8\pi}\int E^2\nabla\varepsilon$. (El plan escribía la expresión
#    intermedia con signo $-$; corrección R1, verificada con sympy y en la §4.)
# 5. **Valor de $\mathcal E_*$.** Con $g=0$, $\sigma_b=0$ y carga fija, $\mathcal E_*=\frac12\int\rho\varphi^*=+W$. Con $\rho=0$ y potenciales fijos,
#    $U^*=W+\frac1{4\pi}\int_{\Gamma_D}g\mathbf D^*\cdot\mathbf n=W-2W=-W$. Por eso la fuerza a potencial fijo es $+\partial_\xi W|_V$, el resultado
#    clásico del intercambio de energía con la batería.

# %%
with section("§1"):
    pass

# %% [markdown]
# ## §2 · Discretización y certificación ("certificar ≠ resolver")
#
# **Primal Q1.** $\varphi_h=\sum_a\varphi_aN_a$ (bilineales), $K_{ab}=\int\varepsilon\nabla N_a\cdot\nabla N_b$, $b_a=\int\rho N_a$,
# $K_{FF}\varphi_F=4\pi b_F-K_{FD}\,I_hg$. Los nodos de $\Gamma_N$ son incógnitas.
#
# **Dual con función de corriente.** $\mathbf D_h=\mathbf D_p+\mathrm{rot}\,\psi_h$, $\psi_h\in Q1$. Como $\nabla\cdot\mathrm{rot}=0$, el vínculo
# $\nabla\cdot\mathbf D_h=4\pi\rho$ vale para **cualquier** $\psi_h$. Además $\mathbf n\cdot\mathrm{rot}\,\psi=\partial_\tau\psi$, de modo que:
# - en $\Gamma_N$ ($\sigma_b=\mathbf D_p\cdot\mathbf n=0$) la condición esencial es $\psi=$ cte en cada componente conexa (un dof
#   maestro por componente y la primera fija el gauge);
# - en $\Gamma_D$ el término $\frac1{4\pi}\int g\,\partial_\tau\psi_h$ es lineal en $\psi$ y se integra arista por arista.
#
# Mínimo: $K'\psi=-(f+\ell)$ con $K'_{ab}=\int\varepsilon^{-1}\nabla N_a\cdot\nabla N_b$.
#
# **Solución particular local.** Para una gaussiana 2D de carga $q$:
# $\mathbf D_p=\frac{2q(1-e^{-r^2/2\sigma^2})}{r^2}(\mathbf r-\mathbf r_0)$. Es la misma implementación para el FEM y para la red.
#
# **Cuadratura independiente.** Se resuelve con Gauss 6 y se certifica con Gauss 12 y 16, en objetos de malla
# distintos (con celdas cortadas: niveles 6 y 7). El margen es $\delta_q=|{\rm diferencia}|+64u\sum|w_if_i|$ (el piso de
# redondeo es la desviación D-E3-1) y el certificado se escribe $L-\delta_q^L\le\mathcal E_*\le U+\delta_q^U$.
#
# **Dato de Dirichlet no bilineal (R2).** Se certifica con $\tilde\varphi=\varphi_h+\mathcal R_h(g-I_hg)$, que tiene traza exacta $g$; la
# corrección $\delta_g$ se reporta.

# %% [markdown]
# **C1a. Afirmación:** $L_h\le\mathcal E_*\le U_h$ para *cualquier* $\varphi_h,\psi_h$. **Método:** 200 pares aleatorios por malla ($n=8,16,32$),
# no centrados en el óptimo, con amplitudes log-uniformes en $[10^{-3},10^3]$, más un ataque adversario: Nesterov durante
# 500 pasos sobre el funcional **evaluado con la cuadratura de certificación**. Referencia: $[L_{256},U_{256}]$ del problema
# base PB (disco suave con $\varepsilon_{\max}=5$ y dos gaussianas $q=1,-0.7$, $\sigma=0.08$).

# %%
from vsandwich.benchmark import claims_fem as CF
from vsandwich.benchmark.runner import certified_direct

with section("§2"):
    REF = certified_direct(cases.pb(), 256)
    L256, U256 = REF.bounds.L, REF.bounds.U
    print(f"[L_256, U_256] = [{L256:.10f}, {U256:.10f}]  (δq = {REF.bounds.dq_L:.1e}, {REF.bounds.dq_U:.1e}); "
          f"t = {REF.solve_seconds + REF.certify_seconds:.1f} s")
    v, d1a = CF.c1a((L256, U256)); record(v)
    FIG.fig_c1a(d1a["L"], d1a["U"], (L256, U256), d1a["adversary"]); plt.show()
    v, d2a = CF.c2a(); record(v)

# %% [markdown]
# *Pie de la Fig. 1:* distribución del margen hasta violar el certificado (positivo = sin violación) para cotas
# inferiores (azul, rayado) y superiores (naranja). Las líneas son los iterados adversarios. **C1a: veredicto arriba.**
# **C2a** comprueba $U-L=\frac1{8\pi}\int|\mathbf D_h+\varepsilon\nabla\varphi_h|^2/\varepsilon$ en óptimos, iterados de CG y vectores aleatorios, en cinco
# problemas con fronteras distintas.

# %% [markdown]
# ## §3 · Convergencia del sándwich en el problema base
#
# **C1b.** Con $\varepsilon$ suave, la brecha es $O(h^2)$ y los intervalos están anidados ($V_h\subset V_{h/2}$ en ambos lados).
# **C2b.** $(W-L)+(U-W)=U-L$ con ambas partes $\ge0$ (S1, $W=\pi/16$ analítico). **C2c.** El integrando de la brecha
# como indicador local del error primal (S1b).

# %%
with section("§3"):
    v, d1b = CF.c1b(); record(v)
    rows = d1b["rows"]
    t1 = pd.DataFrame(rows)[["n", "L", "U", "gap", "dq_L", "dq_U", "t_solve", "t_cert"]]
    t1["(U-L)/W"] = t1["gap"] / (0.5 * (L256 + U256))
    display(t1.style.format({"L": "{:.8f}", "U": "{:.8f}", "gap": "{:.3e}", "dq_L": "{:.1e}", "dq_U": "{:.1e}",
                             "t_solve": "{:.2f}", "t_cert": "{:.2f}", "(U-L)/W": "{:.2e}"}).set_caption("Tabla 1 · PB: refinamiento"))
    h = 1 / t1["n"].to_numpy()
    FIG.loglog([{"x": h, "y": t1["gap"], "label": "U − L", "fit": d1b["fit"]}], "h (cm)", "brecha (erg/cm)",
               "Fig. 2 · C1b: brecha O(h²) en PB"); plt.show()
    v, d2b = CF.c2b(); record(v)
    display(pd.DataFrame(d2b["rows"]).style.format({"W-L": "{:.4e}", "U-W": "{:.4e}", "U-L": "{:.4e}", "sum_err": "{:.1e}"})
            .set_caption("Tabla 2 · descomposición de la brecha (n = 32)"))
    v, d2c = CF.c2c(); record(v)
    FIG.fig_c2c(d2c["indicator"], d2c["error"], d2c["spearman"]); plt.show()

# %% [markdown]
# **Discusión de C2c.** El indicador suma exactamente la brecha, y su correlación de Spearman con el error local
# **total** (primal + dual) es 1.00 (medido en E4). Para las manufacturadas, el plan fija $\mathbf D_p=(4\pi\int_0^x\rho,0)$, que es
# no nulo en bandas enteras; con él el error dual es unas 7 veces el primal y domina el indicador. Frente al error
# primal solo, que es lo que afirma C2c, el resultado es **REFUTADO**. Es la misma lección de la propuesta: la
# calidad de la cota superior depende de lo local que sea $\mathbf D_p$. La §10 lo confirma, porque el flujo equilibrado
# baja la eficacia de ~6 a ~2.

# %% [markdown]
# ## §4 · Validación física
#
# - **S1a/S1b** (manufacturadas, $W=\pi/16$): orden 2 de $\|\varphi-\varphi_h\|_\infty$ y de $W-L$.
# - **S2** (dos capas, placas $y=0,1$ a potenciales $0,V$, paredes laterales Neumann):
#   $\mathcal E_*=-\frac{V^2}{8\pi}\big(\frac a{\varepsilon_1}+\frac{1-a}{\varepsilon_2}\big)^{-1}$. Con $a=\frac12$ el trial $\varphi_t=Vy$ (caídas iguales) cumple
#   $\mathcal E_*-L_t=\frac1{8\pi}\sum_i\varepsilon_ia_i\big(\tfrac{D}{\varepsilon_i}-V\big)^2$, con $D=V/S$ (R3).
# - **S3** (losa entre placas): $F=\frac12V^2\,dC/dx_s=(\varepsilon-1)V^2/8\pi d$ en S3a. En S3b (losa de espesor $0.6d$ en
#   $y\in[0.2,0.8]$, R4) se compara la diferencia centrada de $\mathcal E_*$ con Hellmann–Feynman.
# - **S4** (cilindro en campo uniforme; el dato de Dirichlet es la solución exacta del plano infinito):
#   $E_{\rm in}=2E_0/(\varepsilon+1)$. La interfaz no está ajustada a la malla, así que se **predice** orden 1 de la brecha.

# %%
from vsandwich.fem.assemble2d import eval_at

with section("§4"):
    v, d3a = CF.c3a(); record(v)
    hh = 1 / np.array([r["n"] for r in d3a["S1a"]["rows"]])
    FIG.loglog([{"x": hh, "y": [r["W-L"] for r in d3a[k]["rows"]], "label": f"{k}: W − L", "fit": d3a[k]["fit_WL"]} for k in ("S1a", "S1b")]
               + [{"x": hh, "y": [r["err_inf"] for r in d3a[k]["rows"]], "label": f"{k}: ‖φ−φ_h‖∞ (statV)", "fit": d3a[k]["fit_err"]}
                  for k in ("S1a", "S1b")], "h (cm)", "error", "Fig. 4 · C3a: orden 2 en las manufacturadas"); plt.show()

    v, d3b = CF.c3b(); record(v)
    sa, sn = d3b["aligned"], certified_direct(cases.s2(0.37), 32)
    yy = np.linspace(0, 1, 401)
    xx = np.full_like(yy, 0.5)
    pa, _, ga = eval_at(sa.mesh, sa.phi, xx, yy)
    pn, _, gn = eval_at(sn.mesh, sn.phi, xx, yy)
    FIG.fig_s2_profiles(yy, pa, -sa.problem.dielectric(xx, yy) * ga, pn, -sn.problem.dielectric(xx, yy) * gn, 0.37); plt.show()

    v, d3c = CF.c3c(); record(v)
    sweep = CF.slab_sweep(cases.s3b, np.linspace(0.3, 0.7, 9), 64)
    FIG.fig_slab(sweep, d3c["S3b"]["F_df"], d3c["S3b"]["F_hf"], None,
                 "Fig. 6 · C3c: losa S3b (espesor 0.6 d); fuerza por diferencia centrada y por Hellmann–Feynman"); plt.show()
    print(f"S3a: F analítica = {d3c['F_analytic']:.10f}, DF = {d3c['S3a']['F_df']:.10f}, HF = {d3c['S3a']['F_hf']:.10f} dyn/cm")

    v, d3d = CF.c3d(); record(v)
    t3 = pd.DataFrame([{"c": c, **r} for c, rr in d3d["rows"].items() for r in rr])[["c", "n", "L", "U", "E_star", "contains", "gap", "dg_L", "Ex_rel_err"]]
    display(t3.style.format({"L": "{:.7f}", "U": "{:.7f}", "E_star": "{:.7f}", "gap": "{:.2e}", "dg_L": "{:.1e}", "Ex_rel_err": "{:.2%}"})
            .set_caption("Tabla 3 · S4: cilindro (E* por cuadratura 1D del borde)"))
    s4 = certified_direct(cases.s4(8.0), 128)
    g = np.linspace(0.005, 0.995, 120)
    GX, GY = np.meshgrid(g, g, indexing="ij")
    _, ex, ey = eval_at(s4.mesh, s4.phi, GX.ravel(), GY.ravel())
    FIG.fig_cylinder(g, g, -ex.reshape(GX.shape), -ey.reshape(GX.shape), s4.problem.dielectric(GX, GY), 0.2, 8.0); plt.show()

# %% [markdown]
# **Discusión.**
#
# - **C3b no alineado.** La parte REFUTADA estaba predicha antes de medir. Dentro de un elemento Q1, $\partial_y\varphi_h$ es
#   continua, así que el salto puntual de $D_y$ en $y=a$ vale $(\varepsilon_2-\varepsilon_1)|\partial_y\varphi_h|=O(1)$. La continuidad de
#   $D_n$ es natural, y por tanto se cumple **en sentido débil**, no punto a punto. El bracket sí contiene $\mathcal E_*$ en todas las mallas,
#   y $U=\mathcal E_*$ exactamente (con interfaz horizontal $\mathbf D^*$ es constante).
# - **C3c.** Las tres vías coinciden a precisión de máquina en S3a. En S3b, con campo de borde, coinciden a $10^{-5}$: es
#   Hellmann–Feynman discreto exacto.
# - **C3d.** El bracket certificado contiene $\mathcal E_*$ siempre y la brecha converge con orden ~1, como se predijo. El error
#   de $E_x$ en el núcleo supera el 2 % para $c\ge32$ a $n=128$: la constante del error de interfaz crece con el contraste.

# %% [markdown]
# ## §5 · Solvers: escalados, recocido, contraste y tiempo hasta el certificado
#
# Para $K$ SPD, CG minimiza $\|e\|_K$ en el subespacio de Krylov y cumple
# $\|e_k\|_K\le2\big(\frac{\sqrt\kappa-1}{\sqrt\kappa+1}\big)^k\|e_0\|_K$; con $\kappa=O(h^{-2})$ da iteraciones $\propto n$. Gauss–Seidel tiene
# $\rho=1-O(h^2)$, es decir, barridos $\propto n^2$. El recocido a baja temperatura es el muestreador de Gibbs de la gaussiana de
# precisión $K/T$ (Gauss–Seidel estocástico) y relaja en $\propto\kappa$. Como $J(x_k)$ es monótona en CG, **cada iteración
# es un certificado**: $L_k\uparrow$, $U_k\downarrow$.

# %%
from vsandwich.benchmark import claims_solvers as CS
from vsandwich.fem.certify import cert_quadrature, certify
from vsandwich.solvers.base import Budget
from vsandwich.solvers.cg import CG
import scipy.sparse.linalg as spla
from vsandwich.solvers.direct import Direct

with section("§5"):
    v, d4a = CS.c4a(); record(v)
    v, d4b = CS.c4b(); record(v)
    FIG.loglog([{"x": d4a["n"], "y": d4a["iters"], "label": "CG: iteraciones", "fit": d4a["fit"]},
                {"x": d4b["n"], "y": d4b["sweeps"], "label": "Gauss–Seidel: barridos", "fit": d4b["fit"]}],
               "n (elementos por lado)", "iteraciones hasta ‖r‖ ≤ 1e-8‖b‖", "Fig. 8 · C4a–b: CG ~ n, Gauss–Seidel ~ n²",
               invert=False); plt.show()
    v, d4c = CS.c4c(); record(v)
    FIG.fig_sa(d4c["budgets"], d4c["sa"], d4c["cg"]); plt.show()
    v, d4d = CS.c4d(); record(v)
    FIG.loglog([{"x": d4d["c"], "y": d4d["iters"][k], "label": k, "fit": d4d["fits"][k]} for k in d4d["iters"]],
               "contraste c = ε_max/ε_min", "iteraciones (n = 64)", "Fig. 10 · C4d: escalado con el contraste", invert=False); plt.show()
    v, d4e = CS.c4e(); record(v)
    t4 = pd.DataFrame([{"c": c, "método": m, **{f"k(τ={t})": r["k"][t] for t in (10.0, 3.0, 1.2)},
                        **{f"T(τ={t}) [s]": r["T"][t] for t in (10.0, 3.0, 1.2)}} for c, dd in d4e.items() for m, r in dd["methods"].items()])
    display(t4.style.format({c: "{:.4f}" for c in t4.columns if c.startswith("T(")}, na_rep="> presupuesto")
            .set_caption("Tabla 4 · tiempo hasta el certificado (n = 64; mediana de 3; −1/NaN = no alcanzado)"))
    # Fig. 11: cotas por iteración (CG, c = 5) y certificación independiente de iterados submuestreados
    s5 = certified_direct(cases.pb(5.0), 64)
    tp = CG().solve(s5.sys_p, np.zeros(s5.sys_p.n), Budget(max_iters=200, rtol=0.0, record_every=1))
    td = CG().solve(s5.sys_d, np.zeros(s5.sys_d.n), Budget(max_iters=200, rtol=0.0, record_every=1))
    sub = lambda t: type(t)(t.iterates[10::10], t.iters[10::10], t.matvecs[10::10], t.seconds[10::10], t.residuals[10::10],
                            t.objective[10::10], t.converged)
    Bc = certify(s5.problem, s5.mesh, cert_quadrature(s5.problem, 64), s5.sys_p, sub(tp), s5.sys_d, sub(td))
    FIG.fig_bounds_iter(tp.objective, td.objective, {"k": [b.k for b in Bc], "L": [b.L for b in Bc], "U": [b.U for b in Bc]},
                        s5.bounds.L, s5.bounds.U, "Fig. 11 · C4e: cotas por iteración de CG (c = 5, n = 64)"); plt.show()
    # C4f: CG propio vs SciPy y directo
    x_ref = Direct().solve(s5.sys_d).final
    tr = CG().solve(s5.sys_d, np.zeros(s5.sys_d.n), Budget(rtol=1e-10))
    cnt = [0]
    x_sp, _ = spla.cg(s5.sys_d.K, s5.sys_d.rhs, rtol=1e-10, maxiter=20000, callback=lambda _: cnt.__setitem__(0, cnt[0] + 1))
    e1, e2 = np.linalg.norm(tr.final - x_ref) / np.linalg.norm(x_ref), np.linalg.norm(tr.final - x_sp) / np.linalg.norm(x_sp)
    from vsandwich.benchmark.metrics import Verdict
    record(Verdict("C4f", "CG propio correcto", f"vs directo {e1:.1e}, vs SciPy {e2:.1e}; iteraciones {int(tr.iters[-1])} vs {cnt[0]}",
                   "<= 1e-7; iteraciones ± 2", e1 <= 1e-7 and e2 <= 1e-7 and abs(int(tr.iters[-1]) - cnt[0]) <= 2))

# %% [markdown]
# **Lectura.** CG escala como $n$ y Gauss–Seidel como $n^2$. El recocido queda 8 órdenes por detrás de CG con el mismo número
# de matvecs: en un problema **convexo** no tiene sentido, y solo lo tendría en energías no convexas (diseño inverso,
# $\varepsilon(E^2)$). H2 ($\sqrt c$) se cumple en el primal y queda **REFUTADA** en el dual, cuyo coeficiente $1/\varepsilon$ escala más suave.
# Jacobi aplana el escalado en ambos. La primera de las tres cotas $k(\tau)$ llega mucho antes que la tolerancia $10^{-8}$: parar
# por certificado ahorra el 75–78 % de las iteraciones.

# %% [markdown]
# ## §6 · Cuadratura explotable
#
# **La lección.** Una red con miles de parámetros evaluada en pocos nodos fijos puede anular el integrando
# **en los nodos**. Entonces la "cota superior" de entrenamiento cae por debajo de una cota inferior certificada, lo que es
# imposible para la integral verdadera. El remedio es usar puntos estratificados **remuestreados** en cada paso, que dan
# un estimador insesgado sin nodos que explotar, y **certificar siempre con una cuadratura independiente y más fina**.
#
# Arquitectura (formas): $X\in\mathbb R^{B\times2}\to(B,32)\to(B,32)\to(B,32)\to(B,)$. Con 5 semillas en paralelo (`vmap`) los
# tensores son $(S,B,\cdot)$, con $S=5$ y $B=48^2$. $\varphi_\theta=16x(1-x)y(1-y)\,\mathrm{MLP}$ y $\mathbf D_\theta=\mathbf D_p+\mathrm{rot}\,\psi_\theta$. Adam con coseno,
# 1500 pasos.

# %%
from vsandwich.benchmark import claims_neural as CN
from vsandwich.neural.training import TrainConfig

with section("§6"):
    CFG = TrainConfig(seed=MASTER_SEED % 1000)
    v, d5a = CN.c5a(CFG, (L256, U256)); record(v)
    r_phi, r_psi = CN._c5b_c6_runs(CFG)
    v, d5b = CN.c5b(r_psi, (L256, U256)); record(v)
    steps = np.arange(1, CFG.steps + 1)
    snap = np.array(d5a["result"].snap_steps)
    FIG.fig_c5(steps, d5a["result"].losses, d5a["U_indep_snap"], snap, r_psi.losses, d5b["U_indep_snap"], L256, U256); plt.show()

# %% [markdown]
# ## §7 · Ritz neuronal certificado frente a FEM
#
# Es el mismo sistema de cotas: $L[\varphi_\theta]$ y $U[\mathbf D_\theta]$ se evalúan con Gauss–Legendre $160^2$, y la comprobación con
# $240^2$ da $\delta_q$. **Validez** (dura): 5/5 semillas encierran la referencia. **Coste:** tiempo por semilla (pared total de
# ambas redes, compilación incluida, dividida entre 5, lo que favorece a la red) frente al FEM que alcanza la misma
# brecha certificada.

# %%
with section("§7"):
    v, d6 = CN.c6(r_phi, r_psi, (L256, U256)); record(v)
    display(pd.DataFrame({"semilla": range(5), "L_θ": d6["L"], "U_θ": d6["U"], "brecha rel.": d6["rel_gap"]})
            .style.format({"L_θ": "{:.6f}", "U_θ": "{:.6f}", "brecha rel.": "{:.2e}"})
            .set_caption(f"Tabla 5 · Ritz neuronal: {d6['t_net']:.1f} s/semilla; FEM n={d6['n_fem']} en {d6['t_fem']:.3f} s"))
    FIG.fig_c6(d6["fem_curve"], d6["net_curve"]); plt.show()

# %% [markdown]
# **Trade-off.** La red certifica (validez 5/5, brecha ~$3\times10^{-3}$), pero el FEM llega a la misma brecha casi dos órdenes
# de magnitud más rápido. En un problema directo único lo que el ML aporta es **la misma garantía** con el mismo
# certificado, no velocidad. Su valor estaría en amortizar sobre familias de $\varepsilon$ (fuera de alcance) y en dominios o
# ecuaciones donde mallar es caro. La interpretabilidad del certificado es idéntica en ambos, porque la cota no
# depende de cómo se obtuvieron los campos.

# %% [markdown]
# ## §8 · Dualidad magnética (ecs. 11.3–11.4)
#
# $E_{\rm mag}[\mathbf A,\mathbf B]=\int\big[-\frac1c\mathbf j\cdot\mathbf A+\frac1{4\pi}(\mathbf B\cdot\nabla\times\mathbf A-\frac12B^2)\big]$, con $A|_{\partial\Omega}=0$ y $\mathbf j=j\hat z$ en 2D.
#
# 1. Restricción $\mathbf B=\nabla\times\mathbf A$: $E_{\rm mag}[A]=\int[-\frac1cjA+\frac1{8\pi}|\nabla A|^2]$ es convexo ⇒ **mínimo**.
# 2. Variar $\mathbf A$ da $\frac1{4\pi}\nabla\times\mathbf B=\frac1c\mathbf j$. Con ese vínculo,
#    $\int\mathbf B\cdot\nabla\times\mathbf A=\int\mathbf A\cdot\nabla\times\mathbf B=\frac{4\pi}c\int\mathbf j\cdot\mathbf A$ (el término de superficie se anula
#    porque $A|_{\partial\Omega}=0$), y entonces $E_{\rm mag}[\mathbf B]=-\int B^2/8\pi$ ⇒ **máximo**.
# 3. $E^*_{\rm mag}=-\frac1{2c}\int jA^*=-W_{\rm mag}$, luego
#    $$\boxed{-E_{\rm mag}[A_h]\le W_{\rm mag}\le\int\frac{B_h^2}{8\pi},\qquad E[A]-E[\mathbf B]=\frac1{8\pi}\int|\mathbf B-\nabla\times\mathbf A|^2 .}$$
#
# **Lectura física.** El campo que se impone por definición cambia de papel. $\mathbf E=-\nabla\varphi$ da la cota **inferior** de
# $W_{\rm elec}$ y $\mathbf B=\nabla\times\mathbf A$ también da una cota **inferior** de $W_{\rm mag}$, pero llega a ella desde un *mínimo* del
# funcional, porque $E^*_{\rm mag}=-W_{\rm mag}$: es el signo de la energía magnética a corrientes fijas. El isomorfismo con
# el código eléctrico es $\rho\leftrightarrow j/c$, $\varphi\leftrightarrow A$, $\varepsilon\leftrightarrow1/\mu$ y $\mathbf D\leftrightarrow(H_y,-H_x)$ (con $\mu=1$, $\mathbf H=\mathbf B$).

# %%
from vsandwich.benchmark import claims_em as CE
from vsandwich.magnetostatics import MagneticProblem, magnetic_bounds

with section("§8"):
    v, d8 = CE.c8(); record(v)
    display(pd.DataFrame(d8["rows"])[["n", "W_lower", "W_upper", "E_A", "E_B", "iso_A", "gap_id"]]
            .style.format({"W_lower": "{:.7f}", "W_upper": "{:.7f}", "E_A": "{:.7f}", "E_B": "{:.7f}", "iso_A": "{:.1e}", "gap_id": "{:.1e}"})
            .set_caption("Tabla 6 · C8′: cotas de W_mag (erg/cm)"))
    mb = magnetic_bounds(MagneticProblem(cases.magnetic_current()), 64)
    g = np.linspace(0, 1, 129)
    GX, GY = np.meshgrid(g, g, indexing="ij")
    A, _, _ = eval_at(mb.solved.mesh, mb.solved.phi, GX.ravel(), GY.ravel())
    FIG.fig_magnetic(g, g, A.reshape(GX.shape)); plt.show()

# %% [markdown]
# ## §9 · 3D con potencial vector y gauge
#
# $\mathbf D_h=\mathbf D_p+\nabla\times\mathbf A_h$, con $\mathbf A_h$ en elementos de arista de Nédélec (primera especie, orden más bajo,
# hexaedros). En el cubo de referencia, las 4 funciones de las aristas $x$ son $\frac1h(1-t)(1-u)\hat x,\dots,\frac1htu\,\hat x$, y las
# de $y$ y $z$ se obtienen por permutación cíclica. Sus rotacionales están en $RT_{[0]}$ y tienen **divergencia exactamente
# nula**, así que $\nabla\cdot\mathbf D_h=4\pi\rho$ para cualquier $\mathbf A_h$. El núcleo de $K'$ son los gradientes discretos. Hay dos
# gauges: (a) árbol–coárbol (árbol "peine", $(n+1)^3-1$ aristas fijadas; sistema reducido SPD; PCG-Jacobi) y (b) CG sobre el
# sistema singular consistente desde $a_0=0$. $U$ es invariante de gauge.

# %%
with section("§9"):
    v, d9 = CE.c9(); record(v)
    t7 = pd.DataFrame([{"caso": k, **r} for k, rr in d9["rows"].items() for r in rr])
    display(t7.style.format({"L": "{:.6f}", "U": "{:.6f}", "gap": "{:.3e}", "dq_L": "{:.1e}", "dq_U": "{:.1e}", "div": "{:.1e}",
                             "gauge_rel": "{:.1e}"}).set_caption("Tabla 7 · C9: sándwich 3D (W(3D-a) = 3π/64 = 0.147262)"))
    FIG.loglog([{"x": 1 / t7[t7.caso == k]["n"].to_numpy(), "y": t7[t7.caso == k]["gap"], "label": f"{k}: U − L",
                 "fit": d9["fit"] if k == "3D-a" else None} for k in ("3D-a", "3D-b")],
               "h (cm)", "brecha (erg)", "Fig. 15 · C9: brecha 3D (Nédélec + Q1 trilineal)"); plt.show()

# %% [markdown]
# ## §10 · Flujos equilibrados
#
# Dado $\varphi_h$ y $f=4\pi\rho$, se construye $\boldsymbol\sigma_h\in RT_{[0]}$ con $\nabla\cdot\boldsymbol\sigma_h=\Pi_0f$ (media por celda).
#
# **Cota (Prager–Synge con oscilación).** Sea $e=\varphi^*-\varphi_h$. Para $v\in H^1_0$:
# $\int\varepsilon\nabla e\cdot\nabla v=\int fv-\int\varepsilon\nabla\varphi_h\cdot\nabla v=\int(f-\Pi_0f)v-\int(\boldsymbol\sigma_h+\varepsilon\nabla\varphi_h)\cdot\nabla v$, usando
# $\int fv=\int(f-\nabla\cdot\boldsymbol\sigma_h)v-\int\boldsymbol\sigma_h\cdot\nabla v$. En cada celda $(f-\Pi_0f)$ tiene media nula, y Payne–Weinberger
# (convexo, constante $\mathrm{diam}/\pi$) da $\int_K(f-\Pi_0f)(v-\bar v_K)\le\frac{\sqrt2h}\pi\frac{\|f-\Pi_0f\|_K}{\sqrt{\min_K\varepsilon}}\|\varepsilon^{1/2}\nabla v\|_K$.
# Con Cauchy–Schwarz y $v=e$:
# $$\|\varepsilon^{1/2}\nabla e\|\le\eta_F+\eta_{\rm osc}\ \Rightarrow\ W-L=\frac{\|\varepsilon^{1/2}\nabla e\|^2}{8\pi}\le\frac{(\eta_F+\eta_{\rm osc})^2}{8\pi}=:U_{\rm eq}-L .$$
#
# La cota **no** necesita ortogonalidad de Galerkin; la construcción local sí la necesita, porque la compatibilidad de los
# parches interiores es $\sum_K\int_K(N_af-\varepsilon\nabla N_a\cdot\nabla\varphi_h)=0$.
#
# - **(a) Global:** $\min\int|\boldsymbol\sigma|^2/\varepsilon$ con $\nabla\cdot\boldsymbol\sigma=\Pi_0f$ (punto de silla, directo).
# - **(b) Local:** por vértice, $\min\|\varepsilon^{-1/2}(\boldsymbol\sigma_a+N_a\varepsilon\nabla\varphi_h)\|_{\omega_a}$ con
#   $\nabla\cdot\boldsymbol\sigma_a=\Pi_0(N_af-\varepsilon\nabla N_a\cdot\nabla\varphi_h)$; se toma $\boldsymbol\sigma_h=\sum_a\boldsymbol\sigma_a$ y, como $\sum_aN_a=1$, $\nabla\cdot\boldsymbol\sigma_h=\Pi_0f$.
#
# **Qué certifica cada método.** La función de corriente certifica **cualquier** iterado (validez sin solución exacta). El
# flujo equilibrado local exige el $\varphi_h$ de Galerkin, es decir, al final del solve.

# %%
with section("§10"):
    v, d10 = CE.c10((16, 32, 64, 128) if EXTENDED else (16, 32, 64)); record(v)
    t8 = pd.DataFrame(d10["rows"])[["case", "n", "W", "L", "stream_index", "global_Ueq", "global_index", "global_div",
                                     "local_Ueq", "local_index", "local_div"]]
    display(t8.style.format({"W": "{:.6f}", "L": "{:.6f}", "global_Ueq": "{:.6f}", "local_Ueq": "{:.6f}", "stream_index": "{:.2f}",
                             "global_index": "{:.2f}", "local_index": "{:.2f}", "global_div": "{:.1e}", "local_div": "{:.1e}"})
            .set_caption("Tabla 8 · C10: flujos equilibrados"))
    FIG.fig_c10(d10["rows"]); plt.show()

# %% [markdown]
# ## §11 · Aplicaciones físicas: homogenización, imágenes y esquinas
#
# Las secciones anteriores verifican el método. Esta lo **usa** para responder preguntas de física con resultados
# certificados. Las tres afirmaciones nuevas (C12–C14) se registraron en `docs/PLAN_APLICACIONES.md` **antes de medir**, con
# sus umbrales, y se reportan en una tabla aparte. El titular del plan original (21 afirmaciones) no cambia.
#
# ### §11.A · Homogenización certificada (C12)
#
# En el condensador de placas ($\varphi=0$ en $y=0$, $\varphi=V$ en $y=1$, laterales Neumann) relleno de un compuesto,
# $\mathcal E_*=-\varepsilon_{\rm eff}V^2/8\pi$. Por tanto, el sándwich da un intervalo certificado para la permitividad efectiva:
# $$\varepsilon_{\rm eff}\in\Big[-\tfrac{8\pi}{V^2}(U_h+\delta_q^U),\ -\tfrac{8\pi}{V^2}(L_h-\delta_q^L)\Big].$$
#
# **Las cotas de Wiener son el sándwich más pobre.** Con $\varphi=Vy$ en $L$ se obtiene $\varepsilon_{\rm eff}\le\langle\varepsilon\rangle$ (capas en paralelo).
# Con $\mathbf D=D_0\hat y=\mathrm{rot}(-D_0x)$ en $U$, optimizando $D_0=V/\langle\varepsilon^{-1}\rangle$, se obtiene
# $\varepsilon_{\rm eff}\ge\langle\varepsilon^{-1}\rangle^{-1}$ (capas en serie). Ambos campos están en los espacios FEM, así que **el intervalo FEM
# siempre está dentro del de Wiener**: es un teorema, y se comprueba en `tests/test_e10_applications.py`.
#
# **Tablero de ajedrez: un valor exacto.** La dualidad $\mathbf D=\mathrm{rot}\,\psi$ que usa el solver dual transforma el problema
# $(\varepsilon,$ Dirichlet arriba/abajo, Neumann a los lados$)$ en $(1/\varepsilon,$ Dirichlet a los lados, Neumann arriba/abajo$)$, y de ahí
# $\varepsilon^y_{\rm eff}[\varepsilon]\,\varepsilon^x_{\rm eff}[\tilde\varepsilon]=\varepsilon_1\varepsilon_2$ (Keller), donde $\tilde\varepsilon$ intercambia las fases. En un tablero $N\times N$ con
# $N$ par, la rotación de 90° intercambia las fases, y queda $\varepsilon_{\rm eff}=\sqrt{\varepsilon_1\varepsilon_2}$ **exactamente, aun siendo finito**.
#
# **Singularidad en los cruces.** Donde se tocan cuatro casillas, $\varphi\sim r^{\lambda}$ con
# $\lambda_{\rm cb}=\frac4\pi\arctan\sqrt{\varepsilon_{\min}/\varepsilon_{\max}}$ (modos par e impar respecto a la diagonal; continuidad de $\varphi$ y de $\varepsilon\partial_\theta\varphi$).
# Así que $|\mathbf E|\sim r^{\lambda-1}$ diverge, y la brecha converge como $O(h^{2\lambda_{\rm cb}})$, no como $O(h^2)$.

# %%
from vsandwich import theory as TH
from vsandwich.benchmark import claims_apps as CA
from vsandwich.fem.certify import cert_quadrature, gap_indicator
from vsandwich.viz import figures_apps as FA

LOG_APPS = VerdictLog()


def record_app(v):
    """Veredictos de las aplicaciones (tabla aparte del plan original)."""
    global LOG_APPS
    LOG_APPS = LOG_APPS.add(v)
    print(f"{v.id}: {v.label}\n  medida : {v.measure}\n  umbral : {v.threshold}")


def field_on_grid(s, k: int = 200):
    """E = -grad(phi_h) y eps en una rejilla k x k de puntos interiores (solo para dibujar)."""
    g = (np.arange(k) + 0.5) / k
    GX, GY = np.meshgrid(g, g, indexing="ij")
    phi, gx, gy = eval_at(s.mesh, s.phi, GX.ravel(), GY.ravel())
    return g, phi.reshape(GX.shape), -gx.reshape(GX.shape), -gy.reshape(GX.shape), s.problem.dielectric(GX, GY)


with section("§11a"):
    v, d12 = CA.c12(); record_app(v)
    t12 = pd.DataFrame(d12["rows"])[["c", "N", "n", "eps_lo_c", "exact", "eps_hi_c", "contains", "rel_width"]]
    display(t12.style.format({"eps_lo_c": "{:.6f}", "exact": "{:.6f}", "eps_hi_c": "{:.6f}", "rel_width": "{:.2e}"})
            .set_caption("Tabla 10 · C12: intervalo certificado de ε_eff del tablero frente a √c"))
    sb = certified_direct(cases.checkerboard(4, 10.0), 128)
    g, _, ex, ey, ee = field_on_grid(sb)
    FA.fig_checkerboard_map(g, g, ex, ey, ee, 4, 10.0); plt.show()
    FA.fig_c12(d12["rows"], d12["fits"]); plt.show()

    fs = np.linspace(0.05, 0.7, 8)
    sweep = CA.disk_sweep(fs, 10.0, 192)
    fgrid = np.linspace(0.0, 0.75, 200)
    w_lo, w_hi = TH.wiener(1.0, 10.0, fgrid)
    hs_lo, hs_hi = TH.hashin_shtrikman_2d(1.0, 10.0, fgrid)
    ref = {"W_lo": w_lo, "W_hi": w_hi, "HS_lo": hs_lo, "HS_hi": hs_hi, "MG": TH.maxwell_garnett_2d(1.0, 10.0, fgrid),
           "R": TH.rayleigh_square_array(1.0, 10.0, fgrid)}
    FA.fig_disks(sweep, ref, fgrid, 10.0); plt.show()
    t12d = pd.DataFrame(sweep)[["f", "eps_lo_c", "eps_hi_c", "rel_width"]]
    t12d["MG"] = TH.maxwell_garnett_2d(1.0, 10.0, t12d["f"])
    t12d["Rayleigh"] = TH.rayleigh_square_array(1.0, 10.0, t12d["f"])
    display(t12d.style.format("{:.5f}").format({"rel_width": "{:.1e}"}).set_caption("Tabla 11 · arreglo de discos (sin veredicto)"))

# %% [markdown]
# ### §11.B · Carga frente a una interfaz dieléctrica (C13)
#
# Una carga lineal $\lambda$ en el medio $\varepsilon_1$, a distancia $d$ de un semiespacio $\varepsilon_2$, ve una imagen
# $\lambda'=\lambda\frac{\varepsilon_1-\varepsilon_2}{\varepsilon_1+\varepsilon_2}$ en el punto especular. La fuerza normal (positiva = alejándose de la interfaz) es
# $$F_\perp=\frac{\lambda\lambda'}{\varepsilon_1d}\big(1-e^{-d^2/\sigma^2}\big),$$
# donde el factor entre paréntesis es exacto para una gaussiana de anchura $\sigma$ frente a su imagen. Desde el vacío, la carga es
# **atraída** por el dieléctrico. Dentro del dieléctrico, es **repelida** de la interfaz con el vacío: una carga en un medio denso
# "no quiere" salir de él, porque su autoenergía $\propto1/\varepsilon$ crecería.
#
# **Fuerza por Hellmann–Feynman respecto a la posición de la carga.** Con $\varepsilon$ y $g$ fijos solo cuenta $\rho(\mathbf r-\boldsymbol\xi)$, y
# $\mathbf F=-\partial_{\boldsymbol\xi}\mathcal E_*=\int\rho\,\mathbf E_h$ (`fem/forces.py::charge_force`). Un test la compara con la diferencia centrada de $L_h$.
#
# **Paredes.** La caja a tierra añade sus propias imágenes. Se resta la fuerza en el medio uniforme,
# $F_{\rm unif}(\varepsilon_1)=F_{\varepsilon=1}/\varepsilon_1$ (exacto por escalamiento), y se ajusta $\Delta F=A(1-e^{-d^2/\sigma^2})/d+B+Cd$. El coeficiente
# **singular** $A$ no depende de las paredes, cuya contribución es regular cuando $d\to0$.
#
# **Refracción.** $E_t$ es continuo porque $\varphi_h$ lo es, y $D_n$ lo es en sentido débil. Por tanto,
# $\tan\theta_{\rm vac}/\tan\theta_{\rm diel}=\varepsilon_{\rm vac}/\varepsilon_{\rm diel}$: las líneas de campo se doblan hacia la normal al entrar al dieléctrico.

# %%
with section("§11b"):
    v, d13 = CA.c13(); record_app(v)
    t13 = pd.DataFrame([{"ε": e, "configuración": "vacío→medio" if s == "vacuum" else "medio→vacío", "A ajustado": r["A"],
                         "A teórico": r["A_th"], "error": r["rel_err"], "B (paredes)": r["B"]} for (e, s), r in d13["cases"].items()])
    display(t13.style.format({"A ajustado": "{:.5f}", "A teórico": "{:.5f}", "error": "{:.2%}", "B (paredes)": "{:.4f}"})
            .set_caption("Tabla 12 · C13: coeficiente singular de la fuerza de imagen"))
    si = certified_direct(cases.image_charge(4.0, 0.10, "vacuum"), 192)
    g, ph, ex, ey, _ = field_on_grid(si)
    FA.fig_image_field(g, g, ph, ex, ey, 4.0, 0.5, 0.6, cases.INTERFACE_Y); plt.show()
    band = CA.image_energy_band(4.0)
    FA.fig_c13(d13["d"], d13["cases"], cases.IMAGE_SIGMA, band, d13["refraction"], d13["cases"][(4.0, "vacuum")]["F"]); plt.show()

# %% [markdown]
# ### §11.C · Singularidades de esquina (C14)
#
# Una inclusión cuadrada $[0.25,0.75]^2$ con $\varepsilon=c$ se coloca en un campo uniforme ($\varphi=-E_0x$ en el borde, dato bilineal). En cada esquina
# (ángulo interior $\pi/2$), $\varphi\sim r^\lambda f(\theta)$, y el campo excita el modo par respecto a la bisectriz. La continuidad de $\varphi$ y de
# $\varepsilon\partial_\theta\varphi$ en las dos caras da la ecuación de Meixner
# $$c\tan\frac{\lambda\pi}4+\tan\frac{3\lambda\pi}4=0,\qquad \lambda\in(2/3,1),$$
# con $\lambda(1)=1$ (sin singularidad) y $\lambda\to2/3$ cuando $c\to\infty$ (esquina conductora de ángulo exterior $3\pi/2$). La brecha es el
# cuadrado de la norma de energía del error, de modo que converge como $O(h^{2\lambda(c)})$. Esta es la física detrás de que C1b pida $\varepsilon$
# suave, y la razón por la que el campo (y la ruptura dieléctrica) se concentra en las esquinas.

# %%
with section("§11c"):
    v, d14 = CA.c14(); record_app(v)
    t14 = pd.DataFrame([{"c": c, **r} for c, rr in d14["rows"].items() for r in rr])[["c", "n", "L", "U", "gap", "dq_L", "dq_U"]]
    display(t14.style.format({"L": "{:.8f}", "U": "{:.8f}", "gap": "{:.2e}", "dq_L": "{:.1e}", "dq_U": "{:.1e}"})
            .set_caption("Tabla 13 · C14: inclusión cuadrada en campo uniforme"))
    sc = d14["solved"][16.0]
    g, _, ex, ey, ee = field_on_grid(sc)
    ind = gap_indicator(sc.problem, sc.mesh, cert_quadrature(sc.problem, sc.mesh.n).primary, sc.phi, sc.psi)
    FA.fig_corner_map(g, g, np.hypot(ex, ey), ee * ex, ee * ey, ind, sc.mesh.n, 16.0); plt.show()
    polar = CA.polarization_energy()
    FA.fig_c14(d14["rows"], d14["fits"], TH.lambda_corner, polar); plt.show()
    corner = ind.reshape(sc.mesh.n, sc.mesh.n)
    k = sc.mesh.n // 16
    mask = np.zeros_like(corner, bool)
    for cx in (sc.mesh.n // 4, 3 * sc.mesh.n // 4):
        for cy in (sc.mesh.n // 4, 3 * sc.mesh.n // 4):
            mask[cx - k:cx + k, cy - k:cy + k] = True
    print(f"Fracción de la brecha en las 4 vecindades de esquina ({mask.mean():.1%} del área): {corner[mask].sum() / corner.sum():.1%}")

# %% [markdown]
# **Discusión de §11.**
#
# - **C12 (tablero).** El intervalo certificado contiene $\sqrt{\varepsilon_1\varepsilon_2}$ en las 24 configuraciones, y la anchura converge con la
#   pendiente que predice la singularidad del cruce ($1.564$ frente a $2\lambda_{\rm cb}=1.567$ con $c=2$, y $0.780$ frente a $0.780$ con $c=10$). Con $c=100$,
#   $2\lambda_{\rm cb}=0.25$: el intervalo sigue siendo válido, pero se estrecha muy despacio. Ahí está el límite práctico de una malla uniforme, y la
#   motivación concreta del refinamiento adaptativo guiado por el indicador.
# - **Jerarquía de cotas (Fig. 19).** Wiener usa los campos de prueba más pobres (constantes), Hashin–Shtrikman añade la isotropía y el sándwich FEM
#   usa toda la geometría. La cota inferior certificada sigue a Maxwell-Garnett (= HS$^-$) mientras $f\lesssim0.4$, y se separa de ella al
#   acercarse al empaquetamiento ($f\to\pi/4$), donde dominan las interacciones multipolares entre discos. La cota superior es más holgada:
#   la interfaz curva limita el orden a ~1 (como en C3d), y $\delta_q$ con celdas cortadas es solo un estimador. Con $f\approx0.5$ la curva de
#   Rayleigh roza la cota inferior. Como esa fórmula está truncada y sus coeficientes se citaron de memoria (**verificar**), de esa diferencia
#   no se saca ninguna conclusión.
# - **C13 (imágenes).** El coeficiente singular coincide con la teoría de imágenes en los seis casos, con signo y magnitud correctos: atracción
#   desde el vacío y repulsión desde dentro del dieléctrico, con $A\propto1/\varepsilon_1$. El error es el mismo, $-0.6\,\%$, en los seis. Un sesgo
#   tan uniforme no viene de la física del dieléctrico; apunta a una causa común: la discretización de la gaussiana ($\sigma=0.02$ con $h=1/192$),
#   el término $d^2$ que el modelo $B+Cd$ no captura, o ambos. La refracción se cumple con una mediana de $\approx3\,\%$, que es el error $O(h)$ de la
#   continuidad **débil** de $D_n$ (la misma física que la parte refutada de C3b). Las cotas secantes de la fuerza total,
#   $\big[\frac{L(d_k)-U(d_{k+1})}{\Delta d},\frac{U(d_k)-L(d_{k+1})}{\Delta d}\big]$, salen solo de intervalos de energía certificados, sin derivar nada, y
#   contienen el promedio de la fuerza de Hellmann–Feynman sobre cada intervalo (Simpson, comprobado en los 5 intervalos). La fuerza
#   misma queda certificada, con un ancho relativo del 3–6 %.
# - **C14 (esquinas).** Las pendientes medidas siguen la ecuación de Meixner a $10^{-2}$ ($1.604/1.612$, $1.417/1.418$, $1.347/1.348$), y el control
#   $c=1$ es exacto a nivel de redondeo. La brecha se concentra en las cuatro esquinas, que son el punto donde un dieléctrico real perfora primero.
#   Esto explica por qué el orden 2 (C1b) exige $\varepsilon$ suave, y da contexto físico a las refutaciones de alto contraste (C3d, C4d). A igual
#   área, el cuadrado almacena más energía de polarización que el disco: sus esquinas concentran el campo.

# %% [markdown]
# ## §12 · Discusión y límites
#
# - **Rigor "hasta cuadratura".** Las cotas son rigurosas si las integrales son exactas. Se certifican con dos cuadraturas
#   independientes y más finas que la de resolución, y el margen $\delta_q$ lleva un piso de redondeo. Con $\varepsilon$ discontinuo y
#   una interfaz curva, $\delta_q$ por niveles $\ell,\ell+1$ es un estimador grueso (no monótono en $\ell$: E1).
# - **Dato de Dirichlet interpolado** (S4): se usa la extensión $\tilde\varphi$ con traza exacta, y $\delta_g=O(h^2)$ se reporta.
# - **Interfaz no ajustada:** orden 1 de la brecha (predicho y medido) y error de $E_x$ creciente con el contraste.
# - **Novedad.** La teoría es clásica (Prager–Synge, energía complementaria, flujos equilibrados). Lo que aporta este
#   trabajo es la comparación por **tiempo hasta el certificado**, el escalado con el contraste y la certificación
#   uniforme de solvers clásicos y de Ritz neuronal con el mismo posprocesado.
# - **Qué aporta el ML y qué no.** Aporta campos de prueba sin malla con la misma garantía (C6), y tiene un riesgo concreto
#   y medido: la explotación de la cuadratura (C5a). No aporta velocidad en un problema directo único.
# - **Trade-offs.** Función de corriente: barata y certifica cualquier iterado, pero sensible a $\mathbf D_p$. Flujos equilibrados:
#   cota más ajustada (índice ~2), pero solo al final. Ritz neuronal: flexible, ~70× más caro. Precondicionar es
#   decisivo con contraste alto, y GS y el recocido no son competitivos.
# - **Afirmaciones refutadas.** C2c, C3b (parte no alineada), C3d (parte $E_x$) y C4d (dual). Se reportan con su medida y
#   explicación; ningún umbral se modificó.
# - **Aplicaciones (§11).** C12–C14 se registraron antes de medir y se reportan aparte (Tabla 14).

# %% [markdown]
# ## §13 · Conclusiones: tabla de veredictos (generada por el notebook)

# %%
with section("§13"):
    final = LOG.table()
    display(final.style.map(lambda s: "font-weight:bold" if s == "REFUTADA" else "", subset=["Veredicto"])
            .set_caption("Tabla 9 · veredictos (umbrales fijados antes de medir)"))
    total = time.perf_counter() - T0
    est = {"§0": 20, "§1": 5, "§2": 60, "§3": 60, "§4": 120, "§5": 150, "§6": 90, "§7": 150, "§8": 20, "§9": 120, "§10": 90, "§11a": 120, "§11b": 90, "§11c": 90, "§13": 10}
    display(pd.DataFrame([{"sección": k, "medido [s]": SECTION_TIMES.get(k, float("nan")), "estimado en el plan [s]": est.get(k)}
                          for k in est]).style.format({"medido [s]": "{:.1f}"}))
    display(LOG_APPS.table().style.map(lambda s: "font-weight:bold" if s == "REFUTADA" else "", subset=["Veredicto"])
            .set_caption("Tabla 14 · aplicaciones C12–C14 (registradas en docs/PLAN_APLICACIONES.md antes de medir)"))
    n_ok = sum(v.passed for v in LOG.items)
    print(f"{n_ok}/{len(LOG.items)} afirmaciones APROBADAS · tiempo total {total:.0f} s de {BUDGET_S} s "
          f"({'dentro' if total <= BUDGET_S else 'FUERA'} del presupuesto)")
    print(f"Aplicaciones: {sum(v.passed for v in LOG_APPS.items)}/{len(LOG_APPS.items)} APROBADAS")

# %% [markdown]
# ## Apéndice A · Unidades gaussianas → SI
#
# | Gaussiano | SI |
# |---|---|
# | $\nabla\cdot\mathbf D=4\pi\rho$ | $\nabla\cdot\mathbf D=\rho$ |
# | $W=\int D^2/8\pi\varepsilon$ | $W=\int D^2/2\varepsilon_0\varepsilon_r$ |
# | $\varepsilon_{\rm gauss}$ | $\varepsilon_r$ |
#
# Los factores de la tabla siguiente salen de `units.py` y se comprueban aquí con la ley de Coulomb (1 statC a 1 cm de
# 1 statC ejerce 1 dyn) y con la capacitancia de una esfera de 1 cm.

# %%
from vsandwich import units as U_

display(pd.DataFrame([{"magnitud": c.quantity, "gaussiano": c.gaussian, "SI": c.si, "valor SI": f"{c.factor:.6e}"}
                      for c in U_.conversion_table()]))
F = U_.STATCOULOMB_IN_C**2 / (4 * np.pi * U_.EPS0_SI * 0.01**2)
print(f"Coulomb: {F:.10e} N (1 dyn = {U_.DYNE_IN_N:.0e} N) · esfera 1 cm: {4 * np.pi * U_.EPS0_SI * 0.01:.6e} F vs {U_.CM_CAPACITANCE_IN_F:.6e} F")

# %% [markdown]
# ## Apéndice B · Flujos equilibrados en 3D (solo teoría)
#
# En hexaedros, $\boldsymbol\sigma_h\in RT_{[0]}$ (flujos normales por cara, con componente $i$ lineal en $x_i$). El problema local por
# vértice tiene la misma forma que en 2D sobre el parche de 8 hexaedros:
# $\min\|\varepsilon^{-1/2}(\boldsymbol\sigma_a+N_a\varepsilon\nabla\varphi_h)\|_{\omega_a}$ con $\nabla\cdot\boldsymbol\sigma_a=\Pi_0(N_af-\varepsilon\nabla N_a\cdot\nabla\varphi_h)$ y flujo nulo en
# $\partial\omega_a$ (o en $\partial\omega_a\setminus\Gamma_D$). La compatibilidad es la ortogonalidad de Galerkin con $N_a$. La cota es idéntica, con
# Payne–Weinberger $\mathrm{diam}(K)/\pi=\sqrt3h/\pi$ en el término de oscilación:
# $W-L\le\frac1{8\pi}\big(\eta_F+[\sum_K\frac{3h^2}{\pi^2}\frac{\|f-\Pi_0f\|_K^2}{\min_K\varepsilon}]^{1/2}\big)^2$. Frente al dual con Nédélec de la §9, no necesita gauge ni
# solución particular $\mathbf D_p$, pero solo certifica el $\varphi_h$ de Galerkin. *(Derivación sin implementar ni verificar
# numéricamente.)*
#
# ## Apéndice C · Reproducibilidad
#
# Hilos BLAS a 1 y XLA de un solo hilo; semilla maestra `MASTER_SEED`; las claves de JAX derivan de ella; `float64`
# siempre. El paquete, con sus tests, se reconstruye desde `vsandwich2_codigo.md` (`python unpack.py`;
# `bash scripts/run_tests.sh`). Versiones y plataforma: primera celda.
#
# ## Apéndice D · Referencias (citadas de memoria; **verificar** antes de citar formalmente)
#
# - J. Schwinger, L. DeRaad, K. Milton, W.-Y. Tsai, *Classical Electrodynamics*, Cap. 11.
# - W. Prager, J. L. Synge (1947), *Q. Appl. Math.* 5 — hipercírculo. **verificar**
# - L. E. Payne, H. F. Weinberger (1960), *Arch. Rational Mech. Anal.* 5 — constante de Poincaré en convexos. **verificar**
# - D. Braess, J. Schöberl (2008), *Math. Comp.* 77 — estimador equilibrado. **verificar**
# - A. Ern, M. Vohralík (2015), *SIAM J. Numer. Anal.* 53 — robustez en el grado polinómico. **verificar**
# - J.-C. Nédélec (1980), *Numer. Math.* 35 — elementos de arista. **verificar**
# - M. R. Hestenes, E. Stiefel (1952), *J. Res. NBS* 49 — gradiente conjugado. **verificar**
# - W. E, B. Yu (2018), *Commun. Math. Stat.* 6 — Deep Ritz. **verificar**
