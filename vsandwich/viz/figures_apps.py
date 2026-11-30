r"""Figuras 17–23 de las aplicaciones C12–C14. Reciben datos ya medidos (no calculan cotas) y usan la paleta validada.
"""
from __future__ import annotations

from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from ..theory import gaussian_image_factor
from .figures import _no_minor_labels
from .style import C3, C4, C5, INK, LINES, LOWER, MARKERS, PALETTE, SEQ, UPPER


def _field_map(ax, x, y, Emag, Dx, Dy):
    pos = Emag[Emag > 0]
    im = ax.imshow(Emag.T, origin="lower", extent=(0, 1, 0, 1), cmap=SEQ,
                   norm=LogNorm(vmin=float(np.percentile(pos, 1)), vmax=float(pos.max())))
    ax.streamplot(x, y, Dx.T, Dy.T, color=INK, density=1.2, linewidth=0.6, arrowsize=0.6)
    ax.set(xlabel="x (cm)", ylabel="y (cm)")
    ax.set_aspect("equal")
    ax.grid(False)
    return im


def fig_checkerboard_map(x, y, Ex, Ey, eps, N: int, c: float):
    fig, ax = plt.subplots(figsize=(5.0, 4.4))
    im = _field_map(ax, x, y, np.hypot(Ex, Ey), eps * Ex, eps * Ey)
    for k in range(1, N):
        ax.axvline(k / N, color=UPPER, lw=0.8, ls="--", alpha=0.7)
        ax.axhline(k / N, color=UPPER, lw=0.8, ls="--", alpha=0.7)
    ax.set_title(f"Fig. 17 · tablero {N}×{N}, c = {c:g}: |E| (log) y líneas de D\n"
                 r"el campo se concentra en los cruces, $|\mathbf{E}|\sim r^{\lambda-1}$")
    fig.colorbar(im, ax=ax, shrink=0.8, label="|E| (statV/cm)")
    return fig


def fig_c12(rows: list[dict], fits: dict):
    fig, axs = plt.subplots(1, 2, figsize=(10.0, 3.9))
    cs = sorted({r["c"] for r in rows})
    for k, c in enumerate(cs):
        rr = [r for r in rows if r["c"] == c and r["N"] == 2]
        lab = f"c = {c:g}"
        if c in fits:
            f, p = fits[c]
            lab += f": pendiente {f.slope:.2f} (2λ = {p:.2f})"
        axs[0].loglog(1 / np.array([r["n"] for r in rr], float), [r["rel_width"] for r in rr],
                      marker=MARKERS[k], ls=LINES[k], color=PALETTE[k + 2], label=lab)
    axs[0].invert_xaxis()
    _no_minor_labels(axs[0])
    axs[0].set(xlabel="h (cm)", ylabel=r"anchura relativa de $[\varepsilon_{lo},\varepsilon_{hi}]$", title="convergencia (N = 2)")
    axs[0].legend(fontsize=8)
    Ns = sorted({r["N"] for r in rows})
    k = 0
    for ci, c in enumerate(cs):
        for N in Ns:
            rr = [r for r in rows if r["c"] == c and r["N"] == N]
            n = np.array([r["n"] for r in rr], float) * (1 + 0.07 * (k - 2.5))
            s = np.sqrt(c)
            axs[1].vlines(n, (np.array([r["eps_lo_c"] for r in rr]) - s) / s, (np.array([r["eps_hi_c"] for r in rr]) - s) / s,
                          color=PALETTE[ci + 2], lw=4 if N == Ns[0] else 2, alpha=1.0 if N == Ns[0] else 0.6,
                          label=f"c={c:g}, N={N}")
            k += 1
    axs[1].axhline(0, color=INK, lw=1)
    axs[1].set_xscale("log", base=2)
    axs[1].set_yscale("symlog", linthresh=1e-4)
    axs[1].set(xlabel="n", ylabel=r"$(\varepsilon-\sqrt{c})/\sqrt{c}$", title=r"intervalos certificados frente a $\sqrt{\varepsilon_1\varepsilon_2}$")
    axs[1].legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    fig.suptitle("Fig. 18 · C12: homogenización certificada del tablero (Keller–Dykhne)", color=INK, fontsize=10)
    return fig


def fig_disks(sweep: list[dict], ref: dict[str, np.ndarray], fgrid: np.ndarray, c: float):
    fig, axs = plt.subplots(1, 2, figsize=(10.0, 3.9))
    f = np.array([r["f"] for r in sweep])
    lo = np.array([r["eps_lo_c"] for r in sweep])
    hi = np.array([r["eps_hi_c"] for r in sweep])
    for ax, norm in zip(axs, (False, True)):
        base = ref["MG"] if norm else np.ones_like(fgrid)
        bp = np.interp(f, fgrid, base)
        ax.fill_between(fgrid, ref["W_lo"] / base, ref["W_hi"] / base, color=INK, alpha=0.08, label="Wiener")
        ax.fill_between(fgrid, ref["HS_lo"] / base, ref["HS_hi"] / base, color=C4, alpha=0.25, label="Hashin–Shtrikman")
        ax.plot(fgrid, ref["MG"] / base, color=C3, ls="-.", lw=1.4, label="Maxwell-Garnett (= HS⁻)")
        ax.plot(fgrid, ref["R"] / base, color=C5, ls=":", lw=1.8, label="Rayleigh (verificar)")
        ax.vlines(f, lo / bp, hi / bp, color=UPPER, lw=5, label="sándwich FEM certificado")
        ax.set(xlabel="fracción de área f")
    axs[0].set(ylabel=r"$\varepsilon_{\rm eff}$", title=f"arreglo 3×3 de discos, c = {c:g}")
    axs[1].set(ylabel=r"$\varepsilon_{\rm eff}/\varepsilon_{\rm MG}$", title="relativo a Maxwell-Garnett")
    axs[1].set_ylim(0.98, float(np.max(hi / np.interp(f, fgrid, ref["MG"]))) * 1.06)
    axs[0].legend(fontsize=7)
    fig.suptitle("Fig. 19 · jerarquía de cotas: Wiener ⊃ Hashin–Shtrikman ⊃ sándwich FEM", color=INK, fontsize=10)
    return fig


def fig_image_field(x, y, phi, Ex, Ey, eps_val: float, x0: float, y0: float, a: float):
    fig, ax = plt.subplots(figsize=(5.0, 4.4))
    lim = float(np.percentile(np.abs(phi), 99))
    im = ax.imshow(phi.T, origin="lower", extent=(0, 1, 0, 1), cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax.streamplot(x, y, Ex.T, Ey.T, color=INK, density=1.5, linewidth=0.6, arrowsize=0.6)
    ax.axhspan(0, a, color=C3, alpha=0.10)
    ax.axhline(a, color=C3, lw=1.5)
    ax.plot([x0], [y0], marker="o", color=UPPER, ms=6)
    ax.text(0.03, a - 0.06, f"ε = {eps_val:g}", color=C3, fontsize=9)
    ax.text(0.03, a + 0.03, "vacío", color=INK, fontsize=9)
    ax.set(xlabel="x (cm)", ylabel="y (cm)",
           title="Fig. 20 · carga frente a un dieléctrico: φ y líneas de E\n(refracción en la interfaz; caja a tierra)")
    ax.set_aspect("equal")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="φ (statV)")
    return fig


def fig_c13(d: np.ndarray, cases_: dict, sigma: float, band: list[dict], refr: dict, F_hf: np.ndarray):
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.9))
    dd = np.linspace(d.min(), d.max(), 100)
    for k, ((eps, side), r) in enumerate(sorted(cases_.items(), key=lambda kv: (kv[0][1], kv[0][0]))):
        col = PALETTE[k % 5] if k < 5 else INK
        lab = f"ε={eps:g}, {'vacío→medio' if side == 'vacuum' else 'medio→vacío'}"
        axs[0].plot(d, r["dF"], marker=MARKERS[k % 5], ls="none", color=col, label=lab)
        axs[0].plot(dd, r["A_th"] * gaussian_image_factor(dd, sigma) / dd + r["B"] + r["C"] * dd, color=col, lw=1, alpha=0.7)
    axs[0].axhline(0, color=INK, lw=0.8)
    axs[0].set(xlabel="d (cm)", ylabel=r"$\Delta F_\perp$ (dyn/cm)", title="fuerza de imagen (+ repulsiva); líneas: A teórico")
    axs[0].legend(fontsize=7, ncol=2)
    sec = [r for r in band if "F_sec_lo" in r]
    dm = np.array([0.5 * (r["d"] + r2["d"]) for r, r2 in zip(band[:-1], band[1:])])
    axs[1].vlines(dm, [r["F_sec_lo"] for r in sec], [r["F_sec_hi"] for r in sec], color=C3, lw=6, alpha=0.6,
                  label="secante certificada (de [L, U])")
    axs[1].plot(d, F_hf, color=UPPER, marker="s", label=r"Hellmann–Feynman $\int\rho\,E_\perp$")
    axs[1].set(xlabel="d (cm)", ylabel=r"$F_\perp$ (dyn/cm)", title="fuerza total certificada (ε = 4, vacío→medio)")
    axs[1].legend(fontsize=8)
    axs[2].semilogy(refr["x"], np.maximum(refr["rel_err"], 1e-16), color=C5, ls="none", marker=".", ms=3, label="error relativo")
    axs[2].axhline(0.05, color=C4, ls="--", lw=1, label="umbral 5 % (mediana)")
    axs[2].set(xlabel="x en la interfaz (cm)", ylabel=r"$|\varepsilon\,\tan\theta_{vac}/\tan\theta_{diel}-1|$",
               title="ley de refracción (ε = 4, d = 0.10)")
    axs[2].legend(fontsize=8)
    fig.suptitle("Fig. 21 · C13: imágenes, energía certificada y refracción", color=INK, fontsize=10)
    return fig


def fig_corner_map(x, y, Emag, Dx, Dy, indicator: np.ndarray, n: int, c: float):
    fig, axs = plt.subplots(1, 2, figsize=(10.0, 4.4))
    im = _field_map(axs[0], x, y, Emag, Dx, Dy)
    axs[0].add_patch(plt.Rectangle((0.25, 0.25), 0.5, 0.5, fill=False, color=UPPER, lw=1.2, ls="--"))
    axs[0].set_title(f"|E| (log) y líneas de D, c = {c:g}")
    fig.colorbar(im, ax=axs[0], shrink=0.8, label="|E| (statV/cm)")
    ind = indicator.reshape(n, n)
    pos = ind[ind > 0]
    im2 = axs[1].imshow(ind.T, origin="lower", extent=(0, 1, 0, 1), cmap=SEQ,
                        norm=LogNorm(vmin=float(np.percentile(pos, 5)), vmax=float(pos.max())))
    axs[1].set(xlabel="x (cm)", ylabel="y (cm)", title="indicador local de la brecha (por elemento)")
    axs[1].set_aspect("equal")
    axs[1].grid(False)
    fig.colorbar(im2, ax=axs[1], shrink=0.8, label="erg/cm")
    fig.suptitle("Fig. 22 · C14: la brecha vive en las esquinas (singularidad de Meixner)", color=INK, fontsize=10)
    return fig


def fig_c14(rows: dict, fits: dict, lam_fn: Callable[[float], float], polar: list[dict]):
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.9))
    for k, (c, (f, p)) in enumerate(fits.items()):
        rr = rows[c]
        axs[0].loglog(1 / np.array([r["n"] for r in rr], float), [r["gap"] for r in rr], marker=MARKERS[k], ls=LINES[k],
                      color=PALETTE[k + 2], label=f"c = {c:g}: {f.slope:.2f} (2λ = {p:.2f})")
    axs[0].invert_xaxis()
    _no_minor_labels(axs[0])
    axs[0].set(xlabel="h (cm)", ylabel="U − L (erg/cm)", title="brecha frente a h")
    axs[0].legend(fontsize=8)
    cc = np.logspace(0, 3, 200)
    lam2 = np.array([2 * lam_fn(c) for c in cc])
    axs[1].semilogx(cc, lam2, color=INK, lw=1.5, label=r"$2\lambda(c)$ (Meixner)")
    axs[1].fill_between(cc, lam2 - 0.15, lam2 + 0.15, color=C4, alpha=0.15, label="umbral ± 0.15")
    for c, (f, _) in fits.items():
        axs[1].errorbar([c], [f.slope], yerr=[[f.slope - f.lo], [f.hi - f.slope]], fmt="o", color=UPPER, capsize=3)
    axs[1].axhline(2, color=LOWER, ls=":", lw=1, label="orden 2 (ε suave)")
    axs[1].axhline(4 / 3, color=C5, ls=":", lw=1, label="4/3 (esquina conductora)")
    axs[1].set(xlabel="contraste c", ylabel="pendiente de la brecha", title="orden medido frente a la teoría")
    axs[1].legend(fontsize=7)
    c = np.array([r["c"] for r in polar])
    for key, lab, col, mk in (("sq", "cuadrado", UPPER, "s"), ("disk", "disco (igual área)", LOWER, "o")):
        lo, hi = -np.array([r[f"{key}_hi"] for r in polar]), -np.array([r[f"{key}_lo"] for r in polar])
        axs[2].fill_between(c, lo, hi, color=col, alpha=0.3)
        axs[2].plot(c, 0.5 * (lo + hi), color=col, marker=mk, label=lab)
    axs[2].set_xscale("log")
    axs[2].set(xlabel="contraste c", ylabel=r"$-\Delta\mathcal{E}_*$ (erg/cm)", title="energía de polarización certificada")
    axs[2].legend(fontsize=8)
    fig.suptitle("Fig. 23 · C14: singularidades de esquina y polarizabilidad", color=INK, fontsize=10)
    return fig
