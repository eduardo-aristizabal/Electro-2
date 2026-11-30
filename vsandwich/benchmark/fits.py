r"""Ajustes de pendientes log–log con intervalo de confianza (Sec. 4).

`loglog_slope(x, y)`: OLS de $\log y=\alpha+p\log x$; IC al 95 % con t de Student ($\nu=k-2$).
`bootstrap_slope`: para medidas con varias semillas, remuestreo de semillas por punto.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats


@dataclass(frozen=True)
class SlopeFit:
    slope: float
    lo: float
    hi: float
    intercept: float

    def within(self, a: float, b: float) -> bool:
        """El estimador puntual cae en [a, b] (criterio de los umbrales del plan)."""
        return a <= self.slope <= b

    def __str__(self) -> str:
        return f"{self.slope:.3f} [{self.lo:.3f}, {self.hi:.3f}]"


def loglog_slope(x: ArrayLike, y: ArrayLike) -> SlopeFit:
    lx, ly = np.log(np.asarray(x, float)), np.log(np.abs(np.asarray(y, float)))
    res = stats.linregress(lx, ly)
    k = lx.size
    half = stats.t.ppf(0.975, k - 2) * res.stderr if k > 2 else np.nan
    return SlopeFit(float(res.slope), float(res.slope - half), float(res.slope + half), float(res.intercept))


def bootstrap_slope(x: ArrayLike, Y: ArrayLike, n_boot: int = 2000, seed: int = 0) -> SlopeFit:
    """Y de forma (n_x, n_semillas): remuestrea semillas en cada x y ajusta la mediana."""
    x, Y = np.asarray(x, float), np.asarray(Y, float)
    rng = np.random.default_rng(seed)
    point = loglog_slope(x, np.median(Y, axis=1)).slope
    idx = rng.integers(0, Y.shape[1], size=(n_boot, *Y.shape))
    samples = np.median(np.take_along_axis(Y[None], idx, axis=2), axis=2)
    slopes = np.array([loglog_slope(x, s).slope for s in samples])
    lo, hi = np.percentile(slopes, [2.5, 97.5])
    return SlopeFit(float(point), float(lo), float(hi), float("nan"))
