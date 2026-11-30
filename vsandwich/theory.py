r"""Referencias analíticas de las aplicaciones C12–C14 (docs/PLAN_APLICACIONES.md).

- Wiener: $\langle\varepsilon^{-1}\rangle^{-1}\le\varepsilon_{\rm eff}\le\langle\varepsilon\rangle$ (el sándwich con $\varphi=Vy$ y $\mathbf D=D_0\hat y$).
- Hashin–Shtrikman 2D (compuesto isótropo de dos fases):
  $\varepsilon_{\rm HS}^{-}=\varepsilon_1+\dfrac{f_2}{1/(\varepsilon_2-\varepsilon_1)+f_1/(2\varepsilon_1)}$ con $\varepsilon_1<\varepsilon_2$, y $\varepsilon_{\rm HS}^{+}$ intercambiando las fases.
- Maxwell-Garnett 2D: $\varepsilon_{\rm MG}=\varepsilon_1\frac{1+f\beta}{1-f\beta}$, $\beta=\frac{\varepsilon_2-\varepsilon_1}{\varepsilon_2+\varepsilon_1}$ (coincide con $\varepsilon_{\rm HS}^-$).
- Rayleigh para un arreglo cuadrado de cilindros (coeficientes citados de memoria; **verificar**):
  $\varepsilon/\varepsilon_1=1+\dfrac{2f\beta}{1-f\beta-0.305827f^4\beta^2/(1-1.402958f^8\beta^2)-0.013362f^8\beta^2}$.
- Exponentes de singularidad: esquina recta de una inclusión, $c\tan\frac{\lambda\pi}4+\tan\frac{3\lambda\pi}4=0$ (menor raíz en
  $(2/3,1)$); cruce de tablero, $\lambda=\frac4\pi\arctan\sqrt{\varepsilon_{\min}/\varepsilon_{\max}}$.
- Imagen de una carga lineal frente a un semiespacio: $\lambda'=\lambda\frac{\varepsilon_1-\varepsilon_2}{\varepsilon_1+\varepsilon_2}$,
  $F_\perp=\frac{\lambda\lambda'}{\varepsilon_1d}(1-e^{-d^2/\sigma^2})$ para gaussianas de anchura $\sigma$.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq


def wiener(eps1: float, eps2: float, f2: ArrayLike) -> tuple[NDArray, NDArray]:
    r"""$(\langle\varepsilon^{-1}\rangle^{-1},\ \langle\varepsilon\rangle)$ con fracción $f_2$ de la fase 2."""
    f2 = np.asarray(f2, float)
    return 1.0 / ((1 - f2) / eps1 + f2 / eps2), (1 - f2) * eps1 + f2 * eps2


def hashin_shtrikman_2d(eps1: float, eps2: float, f2: ArrayLike) -> tuple[NDArray, NDArray]:
    r"""Cotas HS 2D $(\varepsilon^-,\varepsilon^+)$ para dos fases isótropas con fracción $f_2$ de la fase 2."""
    f2 = np.asarray(f2, float)
    lo, hi = sorted((eps1, eps2))
    f_hi = f2 if eps2 >= eps1 else 1 - f2

    def hs(a: float, b: float, fb: NDArray) -> NDArray:
        fa = 1 - fb
        return a + fb / (1 / (b - a) + fa / (2 * a)) if b != a else a + 0 * fb

    return hs(lo, hi, f_hi), hs(hi, lo, 1 - f_hi)


def maxwell_garnett_2d(eps1: float, eps2: float, f2: ArrayLike) -> NDArray:
    r"""$\varepsilon_1(1+f\beta)/(1-f\beta)$ (inclusiones circulares diluidas de la fase 2)."""
    f2 = np.asarray(f2, float)
    beta = (eps2 - eps1) / (eps2 + eps1)
    return eps1 * (1 + f2 * beta) / (1 - f2 * beta)


def rayleigh_square_array(eps1: float, eps2: float, f2: ArrayLike) -> NDArray:
    """Fórmula de Rayleigh para arreglo cuadrado de cilindros (coeficientes a verificar en la literatura)."""
    f = np.asarray(f2, float)
    b = (eps2 - eps1) / (eps2 + eps1)
    den = 1 - f * b - 0.305827 * f**4 * b**2 / (1 - 1.402958 * f**8 * b**2) - 0.013362 * f**8 * b**2
    return eps1 * (1 + 2 * f * b / den)


def lambda_corner(c: float) -> float:
    r"""Exponente $\lambda$ de $\varphi\sim r^\lambda$ en una esquina recta de una inclusión con $\varepsilon=c$ (modo par)."""
    if c <= 1.0:
        return 1.0
    f = lambda lam: c * np.tan(lam * np.pi / 4) + np.tan(3 * lam * np.pi / 4)  # noqa: E731
    return float(brentq(f, 2 / 3 + 1e-12, 1 - 1e-12, xtol=1e-14))


def lambda_checkerboard(ratio: float) -> float:
    r"""$\lambda=\frac4\pi\arctan\sqrt{\varepsilon_{\min}/\varepsilon_{\max}}$ en el cruce de cuatro casillas."""
    r = max(ratio, 1.0 / ratio)
    return float(4 / np.pi * np.arctan(np.sqrt(1.0 / r)))


def image_coefficient(eps1: float, eps2: float) -> float:
    r"""$\lambda'/\lambda=(\varepsilon_1-\varepsilon_2)/(\varepsilon_1+\varepsilon_2)$ (carga en el medio 1)."""
    return (eps1 - eps2) / (eps1 + eps2)


def image_force_amplitude(eps1: float, eps2: float, q: float = 1.0) -> float:
    r"""$A=q^2\frac{\varepsilon_1-\varepsilon_2}{\varepsilon_1(\varepsilon_1+\varepsilon_2)}$, con $F_\perp\simeq A/d$ (positiva = repulsiva)."""
    return q * q * image_coefficient(eps1, eps2) / eps1


def gaussian_image_factor(d: ArrayLike, sigma: float) -> NDArray:
    r"""$1-e^{-d^2/\sigma^2}$: fuerza entre una gaussiana y su imagen gaussiana separadas $2d$."""
    d = np.asarray(d, float)
    return -np.expm1(-(d / sigma) ** 2)
