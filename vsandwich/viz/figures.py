r"""Figuras del notebook (Figs. 1–16 y diagramas 1–2). Cada función recibe datos ya medidos y devuelve
la figura; no calcula cotas. Ejes con magnitud y unidad gaussiana; log–log con recta ajustada y
pendiente con IC en la leyenda.
"""
from __future__ import annotations

from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import NullFormatter

from ..benchmark.fits import SlopeFit
from .style import C3, C4, C5, INK, LINES, LOWER, MARKERS, PALETTE, SEQ, UPPER


def _no_minor_labels(ax) -> None:
    """Sin etiquetas en las marcas menores de ejes log (se solapan)."""
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())


def _fitline(ax, x, fit: SlopeFit, color: str) -> None:
    xx = np.array([min(x), max(x)])
    ax.plot(xx, np.exp(fit.intercept) * xx**fit.slope, color=color, lw=1, alpha=0.6)


def loglog(series: Sequence[dict[str, Any]], xlabel: str, ylabel: str, title: str = "", invert: bool = True):
    """series: [{x, y, label, fit?}]; color y marcador por posición (orden fijo de la paleta)."""
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    for k, s in enumerate(series):
        lab = s["label"] + (f"  (pendiente {s['fit']})" if s.get("fit") is not None else "")
        ax.loglog(s["x"], s["y"], marker=MARKERS[k % 5], ls=LINES[k % 5], color=s.get("color", PALETTE[k % 5]), label=lab)
        if s.get("fit") is not None and np.isfinite(s["fit"].intercept):
            _fitline(ax, s["x"], s["fit"], s.get("color", PALETTE[k % 5]))
    if invert:
        ax.invert_xaxis()
    _no_minor_labels(ax)
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.legend(fontsize=8)
    return fig


def fig_c1a(L: np.ndarray, U: np.ndarray, ref: tuple[float, float], adversary: list[dict]):
    """Margen a la violación: U_256 - L (> 0) y U - L_256 (> 0), en escala log."""
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    mL, mU = ref[1] - L, U - ref[0]
    n_bad = int((mL <= 0).sum() + (mU <= 0).sum())          # violaciones: se muestran, no se ocultan
    mL, mU = np.maximum(mL, 1e-16), np.maximum(mU, 1e-16)
    bins = np.logspace(np.log10(min(mL.min(), mU.min())), np.log10(max(mL.max(), mU.max())), 40)
    ax.hist(mL, bins=bins, color=LOWER, alpha=0.75, label=r"$U_{256}-L[\varphi_h]$ (inferior)", hatch="//", edgecolor="none")
    ax.hist(mU, bins=bins, color=UPPER, alpha=0.6, label=r"$U[\mathbf{D}_h]-L_{256}$ (superior)", edgecolor="none")
    for a in adversary:
        ax.axvline(ref[1] - a["L"], color=LOWER, ls="--", lw=1.2)
        ax.axvline(a["U"] - ref[0], color=UPPER, ls=":", lw=1.2)
    ax.set_xscale("log")
    ax.text(0.02, 0.95, f"violaciones: {n_bad}", transform=ax.transAxes, color=INK, fontsize=9, va="top")
    ax.set(xlabel="margen hasta violar el certificado (erg/cm)", ylabel="número de pruebas",
           title="Fig. 1 · C1a: ninguna prueba cruza el intervalo de referencia (líneas: adversario)")
    ax.legend(fontsize=8)
    return fig


def fig_c2c(ind: np.ndarray, err: np.ndarray, rho: float):
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.3))
    for ax, a, t in ((axs[0], ind, "integrando de la brecha por celda"), (axs[1], err, r"$\varepsilon|\nabla(\varphi^*-\varphi_h)|^2/8\pi$ por celda")):
        im = ax.imshow(a.T, origin="lower", extent=(0, 1, 0, 1), cmap=SEQ)
        ax.set(title=t, xlabel="x (cm)", ylabel="y (cm)")
        ax.grid(False)
        fig.colorbar(im, ax=ax, shrink=0.8)
    axs[2].loglog(err.ravel(), ind.ravel(), ".", color=C3, ms=3)
    axs[2].set(xlabel="error primal local (erg/cm)", ylabel="indicador local (erg/cm)", title=f"Spearman = {rho:.2f}")
    fig.suptitle("Fig. 3 · C2c (S1b): el indicador sigue al error TOTAL; con el primal solo, REFUTADA", color=INK, fontsize=10)
    return fig


def fig_s2_profiles(y: np.ndarray, phi_a, Dy_a, phi_n, Dy_n, a_n: float):
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.4))
    axs[0].plot(y, phi_a, color=LOWER, marker="o", ms=3, label=r"$a=1/2$ (alineada)")
    axs[0].plot(y, phi_n, color=UPPER, ls="--", label=rf"$a={a_n}$ (no alineada)")
    axs[0].set(xlabel="y (cm)", ylabel=r"$\varphi$ (statV)", title=r"potencial en $x=1/2$")
    axs[1].plot(y, Dy_a, color=LOWER, marker="o", ms=3, label="alineada")
    axs[1].plot(y, Dy_n, color=UPPER, ls="--", label="no alineada")
    axs[1].axvline(a_n, color=INK, lw=0.8, ls=":")
    axs[1].set(xlabel="y (cm)", ylabel=r"$D_y=-\varepsilon\partial_y\varphi_h$ (statC/cm²)", title=r"$D_n$ continuo es condición natural")
    for ax in axs:
        ax.legend(fontsize=8)
    fig.suptitle("Fig. 5 · C3b: dos capas", color=INK, fontsize=10)
    return fig


def fig_slab(sweep: list[dict], F_df: float, F_hf: float, F_an: float | None, title: str):
    xs = np.array([r["x_s"] for r in sweep])
    L, U = np.array([r["L"] for r in sweep]), np.array([r["U"] for r in sweep])
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.4))
    axs[0].fill_between(xs, L, U, color=C3, alpha=0.25, label=r"banda certificada $[L,U]$")
    axs[0].plot(xs, L, color=LOWER, marker="o", label=r"$L$ (inferior)")
    axs[0].plot(xs, U, color=UPPER, marker="s", ls="--", label=r"$U$ (superior)")
    axs[0].set(xlabel=r"posición del borde $x_s$ (cm)", ylabel=r"$\mathcal{E}_*$ (erg/cm)", title=r"$\mathcal{E}_*(x_s)=-W$ a potencial fijo")
    axs[0].legend(fontsize=8)
    labels = ["diferencia centrada", "Hellmann–Feynman"] + (["analítica"] if F_an is not None else [])
    vals = [F_df, F_hf] + ([F_an] if F_an is not None else [])
    axs[1].barh(labels, vals, color=[LOWER, UPPER, C3][: len(vals)], height=0.5)
    for k, v in enumerate(vals):
        axs[1].text(v, k, f"  {v:.6f}", va="center", color=INK, fontsize=8)
    axs[1].set(xlabel="fuerza (dyn/cm)", title="tres vías")
    axs[1].grid(False)
    fig.suptitle(title, color=INK, fontsize=10)
    return fig


def fig_cylinder(x: np.ndarray, y: np.ndarray, Ex: np.ndarray, Ey: np.ndarray, eps: np.ndarray, a: float, c: float):
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    E = np.hypot(Ex, Ey)
    im = ax.imshow(E.T, origin="lower", extent=(0, 1, 0, 1), cmap=SEQ)
    ax.streamplot(x, y, (eps * Ex).T, (eps * Ey).T, color=INK, density=1.1, linewidth=0.7, arrowsize=0.7)
    ax.add_patch(plt.Circle((0.5, 0.5), a, fill=False, color=UPPER, lw=1.5, ls="--"))
    ax.set(xlabel="x (cm)", ylabel="y (cm)", title=f"Fig. 7 · S4, c = {c:g}: |E| (statV/cm) y líneas de D")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8)
    return fig


def fig_sa(budgets, sa: np.ndarray, cg: np.ndarray):
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    b = np.array(budgets)
    for k in range(sa.shape[1]):
        ax.loglog(b, sa[:, k], color=UPPER, alpha=0.35, lw=1)
    ax.loglog(b, np.median(sa, axis=1), color=UPPER, marker="s", ls="--", label="recocido (mediana de 5 semillas)")
    ax.loglog(b, np.maximum(cg, 1e-17), color=LOWER, marker="o", label="CG (mismos matvecs)")
    _no_minor_labels(ax)
    ax.set(xlabel="presupuesto (matvecs equivalentes)", ylabel=r"error relativo de energía",
           title="Fig. 9 · C4c: el recocido no compite en un problema convexo")
    ax.legend(fontsize=8)
    return fig


def fig_bounds_iter(L: np.ndarray, U: np.ndarray, Lc: dict, floor_lo: float, floor_hi: float, title: str):
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    k = np.arange(len(L))
    ax.plot(k, L, color=LOWER, label=r"$L_k$ (residuo)")
    ax.plot(k, U, color=UPPER, ls="--", label=r"$U_k$ (residuo)")
    if Lc:
        ax.plot(Lc["k"], Lc["L"], "o", color=LOWER, ms=5, label="certificada (cuadratura independiente)")
        ax.plot(Lc["k"], Lc["U"], "s", color=UPPER, ms=5)
    gap = floor_hi - floor_lo
    ax.set_ylim(floor_lo - 5 * gap, floor_hi + 5 * gap)
    ax.set(xlabel="iteración de CG k", ylabel="cota (erg/cm)", title=title)
    ax.legend(fontsize=8)
    return fig


def fig_c5(steps: np.ndarray, Utr_fixed, Uind_fixed, snap, Utr_strat, Uind_strat, L256, U256):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, Utr, Uind, t in ((axs[0], Utr_fixed, Uind_fixed, "Gauss–Legendre FIJA 16×16"),
                             (axs[1], Utr_strat, Uind_strat, "estratificada REMUESTREADA 48×48")):
        for s in range(Utr.shape[0]):
            ax.plot(steps, Utr[s], color=LOWER, alpha=0.35, lw=1, label="U de entrenamiento" if s == 0 else None)
            ax.plot(snap, Uind[:, s], color=UPPER, marker="s", ls="--", ms=4, label="U independiente (GL 160²)" if s == 0 else None)
        ax.axhspan(L256, U256, color=C3, alpha=0.4, label=r"$[L_{256},U_{256}]$")
        ax.set_yscale("log")
        _no_minor_labels(ax)
        ax.set(xlabel="paso de Adam", ylabel=r"$U$ (erg/cm)", title=t)
        ax.legend(fontsize=8)
    fig.suptitle("Fig. 12 · C5: con nodos fijos la red 'explota' la cuadratura", color=INK, fontsize=10)
    return fig


def fig_c6(fem: dict, net: dict):
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    ax.loglog(fem["t"], fem["rel_gap"], color=LOWER, marker="o", label="FEM (directo + certificación)")
    for n, t, g in zip(fem["n"], fem["t"], fem["rel_gap"]):
        ax.annotate(f"n={n}", (t, g), textcoords="offset points", xytext=(4, 3), fontsize=7, color=INK)
    for s in range(net["rel_gap"].shape[1]):
        ax.loglog(net["t"], net["rel_gap"][:, s], color=UPPER, ls="--", marker="s", ms=3, alpha=0.7,
                  label="Ritz neuronal (5 semillas)" if s == 0 else None)
    _no_minor_labels(ax)
    ax.set(xlabel="tiempo hasta el certificado por semilla (s)", ylabel=r"brecha relativa certificada $(U-L)/W$",
           title="Fig. 13 · C6: mismo sistema de cotas, coste muy distinto")
    ax.legend(fontsize=8)
    return fig


def fig_magnetic(x: np.ndarray, y: np.ndarray, A: np.ndarray):
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    cs = ax.contour(x, y, A.T, levels=24, cmap=SEQ, linewidths=1.0)
    ax.set(xlabel="x (cm)", ylabel="y (cm)", title=r"Fig. 14 · C8′: líneas de $\mathbf{B}$ = contornos de $A_z$")
    ax.set_aspect("equal")
    ax.grid(False)
    fig.colorbar(cs, ax=ax, shrink=0.8, label=r"$A_z$ (G·cm)")
    return fig


def fig_c10(rows: list[dict]):
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True)
    for ax, case in zip(axs, sorted({r["case"] for r in rows})):
        rr = [r for r in rows if r["case"] == case]
        n = np.array([r["n"] for r in rr])
        for k, (key, lab) in enumerate((("stream_index", "función de corriente"), ("global_index", "RT₀ global"),
                                        ("local_index", "RT₀ local (parches)"))):
            ax.semilogx(n, [r[key] for r in rr], marker=MARKERS[k], ls=LINES[k], color=(UPPER, LOWER, C3)[k], label=lab, base=2,
                        ms=(7, 6, 11)[k], mfc=(None, None, "none")[k], mew=1.6)
        ax.axhspan(1, 4, color=C4, alpha=0.12, label="umbral [1, 4]")
        ax.set(xlabel="n", ylabel=r"índice de eficacia $(U-L)/(W-L)$", title=case)
    axs[0].legend(fontsize=8)
    fig.suptitle("Fig. 16 · C10: índices de eficacia (global y local coinciden a 3 cifras: triángulos huecos)", color=INK, fontsize=10)
    return fig


def _box(ax, xy, text, color, w: float = 0.26):
    ax.add_patch(FancyBboxPatch((xy[0] - w / 2, xy[1] - 0.05), w, 0.1, boxstyle="round,pad=0.01", fc="none", ec=color, lw=1.4))
    ax.text(*xy, text, ha="center", va="center", fontsize=8, color=INK)


def _arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, color=INK, lw=1))


def diagram_logic():
    """Diagrama 1: postulados -> lemas -> teorema -> corolarios."""
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    ax.set_axis_off()
    P = [(0.15, 0.85, "P1 funcional (11.2) con ε"), (0.5, 0.85, "P2 ε>0 acotada"), (0.85, 0.85, "P3 datos de frontera")]
    Lm = [(0.15, 0.6, "Lema 1: estacionario ⇒\n∇·D=4πρ, D=−ε∇φ"), (0.5, 0.6, "Lema 2: D=−ε∇φ ⇒\nmáximo en φ"),
          (0.85, 0.6, "Lema 3: ∇·D=4πρ ⇒\nmínimo en D")]
    T = (0.5, 0.36, "Teorema: L ≤ E* ≤ U\nU−L = (1/8π)∫|D+ε∇φ|²/ε")
    Cs = [(0.1, 0.1, "error certificado"), (0.3, 0.1, "indicador local"), (0.5, 0.1, "esencial vs natural"),
          (0.7, 0.1, "Hellmann–Feynman"), (0.9, 0.1, "E* a Q o V fijos")]
    for x, y, t in P:
        _box(ax, (x, y), t, LOWER)
    for x, y, t in Lm:
        _box(ax, (x, y), t, C3)
    _box(ax, T[:2], T[2], UPPER)
    for x, y, t in Cs:
        _box(ax, (x, y), t, C4, w=0.17)
    for (x, y, _), (x2, y2, _) in zip(P, Lm):
        _arrow(ax, (x, y - 0.05), (x2, y2 + 0.06))
    for x, y, _ in Lm:
        _arrow(ax, (x, y - 0.06), (T[0], T[1] + 0.06))
    for x, y, _ in Cs:
        _arrow(ax, (T[0], T[1] - 0.06), (x, y + 0.05))
    ax.set(xlim=(0, 1), ylim=(0, 1), title="Diagrama 1 · mapa lógico del notebook")
    return fig


def diagram_functional():
    """Diagrama 2: el funcional de dos campos y sus dos restricciones."""
    fig, ax = plt.subplots(figsize=(9.5, 2.8))
    ax.set_axis_off()
    _box(ax, (0.5, 0.8), "E[φ, D] = ∫ ρφ + (1/4π)(D·∇φ + D²/2ε)", INK)
    _box(ax, (0.2, 0.25), "D = −ε∇φ  ⇒  L[φ]\n(máximo: cota INFERIOR)", LOWER)
    _box(ax, (0.8, 0.25), "∇·D = 4πρ  ⇒  U[D]\n(mínimo: cota SUPERIOR)", UPPER)
    _box(ax, (0.5, 0.25), "estacionario:\nL* = E* = U*", C3)
    _arrow(ax, (0.42, 0.75), (0.25, 0.31))
    _arrow(ax, (0.58, 0.75), (0.75, 0.31))
    _arrow(ax, (0.33, 0.25), (0.37, 0.25))
    _arrow(ax, (0.67, 0.25), (0.63, 0.25))
    ax.set(xlim=(0, 1), ylim=(0, 1), title="Diagrama 2 · un funcional, dos restricciones, dos cotas")
    return fig
