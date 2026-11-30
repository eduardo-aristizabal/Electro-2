"""Unidades gaussianas y conversión a SI (Apéndice A del notebook).

Convenciones (Sec. 1 del plan): div D = 4 pi rho, D = eps E, E = -grad phi, por tanto
div(eps grad phi) = -4 pi rho. En 2D las energías, capacitancias y fuerzas son por unidad de
longitud en z.

Factores (exactos salvo c): c = 2.99792458e10 cm/s.
  1 statC = 1/(10 c[m/s]) C = 3.33564095e-10 C
  1 statV = c[m/s]/1e6 V    = 299.792458 V
  1 erg = 1e-7 J ; 1 dyn = 1e-5 N ; 1 cm (capacitancia) = 1/(4 pi eps0 * 1e-2 m) ... = 1.11265005 pF
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np

FOUR_PI: Final[float] = 4.0 * np.pi
EIGHT_PI: Final[float] = 8.0 * np.pi
C_LIGHT_SI: Final[float] = 299_792_458.0          # m/s (exacta)
EPS0_SI: Final[float] = 1.0 / (4e-7 * np.pi * C_LIGHT_SI**2)  # F/m (definición pre-2019; error relativo ~1e-10)

STATCOULOMB_IN_C: Final[float] = 1.0 / (10.0 * C_LIGHT_SI)
STATVOLT_IN_V: Final[float] = C_LIGHT_SI / 1e6
ERG_IN_J: Final[float] = 1e-7
DYNE_IN_N: Final[float] = 1e-5
CM_CAPACITANCE_IN_F: Final[float] = STATCOULOMB_IN_C / STATVOLT_IN_V  # 1 statF = 1 cm


@dataclass(frozen=True)
class Conversion:
    quantity: str
    gaussian: str
    si: str
    factor: float  # valor SI de una unidad gaussiana


def conversion_table() -> tuple[Conversion, ...]:
    """Tabla gaussiano -> SI. Cada factor se comprueba en tests/test_units.py."""
    return (
        Conversion("carga", "1 statC", "C", STATCOULOMB_IN_C),
        Conversion("potencial", "1 statV", "V", STATVOLT_IN_V),
        Conversion("energía", "1 erg", "J", ERG_IN_J),
        Conversion("fuerza", "1 dyn", "N", DYNE_IN_N),
        Conversion("capacitancia", "1 cm (statF)", "F", CM_CAPACITANCE_IN_F),
    )


EQUATION_MAP: Final[tuple[tuple[str, str], ...]] = (
    (r"\nabla\cdot\mathbf D=4\pi\rho", r"\nabla\cdot\mathbf D=\rho"),
    (r"\mathbf D=\varepsilon\mathbf E", r"\mathbf D=\varepsilon_0\varepsilon_r\mathbf E"),
    (r"W=\int D^2/8\pi\varepsilon", r"W=\int D^2/2\varepsilon_0\varepsilon_r"),
    (r"\varepsilon_{\rm gauss}", r"\varepsilon_r"),
)
