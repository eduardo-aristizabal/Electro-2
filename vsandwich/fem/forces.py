r"""Fuerza generalizada sobre el dieléctrico por Hellmann–Feynman (Sec. 2.1, corregida en R1).

Para un parámetro $\xi$ de la geometría, como $(\varphi^*,\mathbf D^*)$ es estacionario solo cuenta la
dependencia explícita de $\varepsilon$:
$$\partial_\xi\mathcal E_*=-\frac1{8\pi}\int E^2\,\partial_\xi\varepsilon,\qquad F_\xi=-\partial_\xi\mathcal E_*=+\frac1{8\pi}\int E^2\,\partial_\xi\varepsilon .$$
Traslación rígida en $x$: $\partial_\xi\varepsilon=-\partial_x\varepsilon$, luego $F_x=-\frac1{8\pi}\int E^2\,\partial_x\varepsilon$.
A nivel discreto la identidad es exacta para $L_h$ (Hellmann–Feynman discreto: $V_h$ y $g$ no
dependen de $\xi$), de modo que diferencia centrada de $L_h$ y la integral con $\nabla\varphi_h$
difieren solo en $O(\Delta\xi^2)$ y cuadratura.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from numpy.typing import NDArray

from ..problems.charges import Charge
from ..quadrature.gauss import Quadrature2D
from ..solvers.base import EIGHT_PI
from .assemble2d import eval_q1
from .mesh2d import Mesh2D


def hf_force_x(mesh: Mesh2D, quad: Quadrature2D, phi: NDArray, d_eps_dx: Callable[[NDArray, NDArray], NDArray]) -> float:
    r"""$F_x=-\frac1{8\pi}\int|\nabla\varphi_h|^2\,\partial_x\varepsilon$ (traslación rígida del cuerpo en $+x$)."""
    total = 0.0
    for b in quad.blocks:
        X, Y = quad.points(b)
        _, gx, gy = eval_q1(mesh, quad, b, phi)
        total += float(np.sum(quad.weights(b) * (gx**2 + gy**2) * d_eps_dx(X, Y)))
    return -total / EIGHT_PI


def charge_force(mesh: Mesh2D, quad: Quadrature2D, phi: NDArray, charge: Charge) -> tuple[float, float]:
    r"""Fuerza sobre la distribución de carga (C13): $\mathbf F=\int\rho\,\mathbf E_h$, $\mathbf E_h=-\nabla\varphi_h$.

    Hellmann–Feynman respecto a la posición $\boldsymbol\xi$ de la carga: con $\varepsilon$ y $g$ fijos solo cuenta
    $\rho(\mathbf r-\boldsymbol\xi)$, y $\mathbf F=-\partial_{\boldsymbol\xi}\mathcal E_*=-\int\partial_{\boldsymbol\xi}\rho\,\varphi=\int\rho\,\mathbf E$
    (integrando por partes; $\rho\approx0$ en $\partial\Omega$).
    """
    fx = fy = 0.0
    for b in quad.blocks:
        X, Y = quad.points(b)
        _, gx, gy = eval_q1(mesh, quad, b, phi)
        w = quad.weights(b) * charge.density(X, Y)
        fx -= float(np.sum(w * gx))
        fy -= float(np.sum(w * gy))
    return fx, fy
