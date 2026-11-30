"""Estilo único de figuras (rcParams).

Paleta derivada de Okabe–Ito, VALIDADA con el validador de paletas (claro y oscuro: banda de
luminosidad, croma, separación CVD >= 8, contraste >= 3:1). Orden fijo: inferior, superior, 3, 4, 5.
Fondo transparente y tinta gris media (#808080: contraste 3.9:1 en blanco y 4.9:1 en #1a1a19), de
modo que las figuras son legibles en tema claro y oscuro. Cotas inferior/superior se distinguen por
color Y por marcador/estilo de línea.
"""
from __future__ import annotations

import matplotlib as mpl

LOWER = "#3A8CC8"
UPPER = "#D55E00"
C3 = "#009E73"
C4 = "#BB8400"
C5 = "#B5679A"
PALETTE = (LOWER, UPPER, C3, C4, C5)
INK = "#808080"
MARKERS = ("o", "s", "^", "D", "v")
LINES = ("-", "--", "-.", ":", (0, (5, 1, 1, 1)))
SEQ = "Blues"  # secuencial de un solo tono
DIV = "RdBu_r"


def apply() -> None:
    mpl.rcParams.update({
        "figure.facecolor": "none", "axes.facecolor": "none", "savefig.transparent": True,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.titlecolor": INK, "legend.labelcolor": INK, "legend.frameon": False,
        "axes.prop_cycle": mpl.cycler(color=list(PALETTE)),
        "axes.grid": True, "grid.color": INK, "grid.alpha": 0.18, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2.0, "lines.markersize": 7, "font.size": 10, "axes.titlesize": 10.5,
        "figure.dpi": 110, "savefig.dpi": 150, "figure.constrained_layout.use": True,
        "mathtext.fontset": "cm",
    })
