r"""Medidas de C5a, C5b y C6 (Sec. 4). Hiperparámetros del plan: ancho 32, profundidad 3, 1500
pasos, estratificada 48x48, 5 semillas en paralelo (vmap). Evaluación independiente con
Gauss–Legendre global 160x160 y comprobación con 240x240 ($\delta_q=|U_{160}-U_{240}|$).

Coste por semilla en C6 = tiempo de pared total (ambas redes, compilación incluida) / S.
FEM: menor $n$ cuya brecha certificada $\le$ la de la red; tiempo = resolver + certificar (mediana de 3).
"""
from __future__ import annotations

import json
from functools import lru_cache
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..problems import cases
from ..neural.training import TrainConfig, TrainResult, evaluate, fixed_sampler, stratified_sampler, train
from .metrics import Verdict
from .runner import certified_direct

REF_PATH = Path(__file__).resolve().parents[2] / "tests" / "data" / "pb_reference.json"


@lru_cache(maxsize=1)
def pb_reference() -> tuple[float, float]:
    """[L_256, U_256] del PB: del archivo de datos si existe; si no (notebook), se calcula (~15 s)."""
    if REF_PATH.exists():
        r = json.loads(REF_PATH.read_text())["cases"]["5"]
        return r["L"], r["U"]
    B = certified_direct(cases.pb(), 256).bounds
    return B.L, B.U


Ref = tuple[float, float]
SNAP = 100


def c5a(cfg: TrainConfig = TrainConfig(), ref: Ref | None = None) -> tuple[Verdict, dict[str, Any]]:
    p = cases.pb()
    L256, U256 = ref or pb_reference()
    r = train("psi", p, cfg, fixed_sampler(16), snap_every=SNAP)
    U_train = r.losses[:, -1]
    U_ind = evaluate("psi", r.params, p, 160)
    exploit = (U_train < L256) & (U_ind - U_train > 10 * (U256 - L256))
    ok = int(exploit.sum()) >= 4
    return (Verdict("C5a", "Nodos de cuadratura fijos son explotables (U_train < L_256)",
                    f"semillas con explotación: {int(exploit.sum())}/5; U_train={np.round(U_train, 4).tolist()}, U_160={np.round(U_ind, 4).tolist()}",
                    ">= 4/5 semillas con U_train < L_256 y U_indep - U_train > 10 (U_256 - L_256)", ok,
                    {"U_train": U_train, "U_indep": U_ind, "seconds": r.seconds}),
            {"result": r, "U_train": U_train, "U_indep": U_ind, "U_indep_snap": snapshot_curve("psi", r)})


def snapshot_curve(kind: str, r: TrainResult, k: int = 160) -> np.ndarray:
    """Cota independiente (GL k x k) en cada instantánea: (n_snap, S)."""
    return np.array([evaluate(kind, sp, cases.pb(), k) for sp in r.snapshots])


def _c5b_c6_runs(cfg: TrainConfig) -> tuple[TrainResult, TrainResult]:
    p = cases.pb()
    return (train("phi", p, cfg, stratified_sampler(cfg.k_train), snap_every=SNAP),
            train("psi", p, cfg, stratified_sampler(cfg.k_train), snap_every=SNAP))


def c5b(r_psi: TrainResult, ref: Ref | None = None) -> tuple[Verdict, dict[str, Any]]:
    p = cases.pb()
    L256, _ = ref or pb_reference()
    U160, U240 = evaluate("psi", r_psi.params, p, 160), evaluate("psi", r_psi.params, p, 240)
    tail = r_psi.losses[:, -100:].mean(axis=1)
    c1 = U160 >= L256
    c2 = np.abs(U160 - U240) <= 1e-6 * np.abs(U160)
    c3 = np.abs(tail - U160) <= 0.01 * np.abs(U160)
    ok = bool(c1.all() and c2.all() and c3.all())
    return (Verdict("C5b", "Remuestreo + evaluación independiente evitan la explotación",
                    f"U_160>=L_256: {int(c1.sum())}/5; |U_160-U_240|/U máx {np.max(np.abs(U160 - U240) / U160):.1e}; "
                    f"|media(U_train,100)-U_160|/U máx {np.max(np.abs(tail - U160) / U160):.2%}",
                    "5/5: U_indep >= L_256; |U_160-U_240| <= 1e-6|U|; |media U_train - U_indep| <= 1 %", ok,
                    {"U160": U160, "U240": U240, "tail": tail}),
            {"U160": U160, "U240": U240, "tail": tail, "U_indep_snap": snapshot_curve("psi", r_psi)})


def fem_time_to_gap(target: float, ns: tuple[int, ...] = (8, 12, 16, 24, 32, 48, 64, 96, 128), reps: int = 3
                    ) -> tuple[int, float, float]:
    for n in ns:
        s = certified_direct(cases.pb(), n)
        if s.bounds.gap_cert <= target:
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter()
                certified_direct(cases.pb(), n)
                ts.append(time.perf_counter() - t0)
            return n, float(np.median(ts)), s.bounds.gap_cert
    return -1, float("nan"), float("nan")


def c6(r_phi: TrainResult, r_psi: TrainResult, ref: Ref | None = None) -> tuple[Verdict, dict[str, Any]]:
    p = cases.pb()
    L256, U256 = ref or pb_reference()
    L160, L240 = evaluate("phi", r_phi.params, p, 160), evaluate("phi", r_phi.params, p, 240)
    U160, U240 = evaluate("psi", r_psi.params, p, 160), evaluate("psi", r_psi.params, p, 240)
    dqL, dqU = np.abs(L160 - L240), np.abs(U160 - U240)
    valid = (L160 - dqL <= U256) & (U160 + dqU >= L256)
    W = 0.5 * (L256 + U256)
    rel_gap = (U160 - L160 + dqL + dqU) / W
    med_gap = float(np.median(rel_gap))
    t_net = (r_phi.seconds + r_psi.seconds) / r_phi.losses.shape[0]
    n_fem, t_fem, g_fem = fem_time_to_gap(med_gap * W)
    ratio = t_fem / t_net
    ok = bool(valid.all()) and med_gap <= 2e-2 and ratio <= 1 / 20
    return (Verdict("C6", "Ritz neuronal certificado vs FEM",
                    f"válidas {int(valid.sum())}/5; brecha relativa mediana {med_gap:.2e}; red {t_net:.1f} s/semilla vs "
                    f"FEM n={n_fem} {t_fem:.3f} s (razón {ratio:.1e})",
                    "validez 5/5; brecha relativa mediana <= 2e-2; FEM <= 1/20 del tiempo", ok,
                    {"L160": L160, "U160": U160, "dqL": dqL, "dqU": dqU, "rel_gap": rel_gap, "t_net": t_net,
                     "n_fem": n_fem, "t_fem": t_fem, "gap_fem": g_fem}),
            {"L": L160, "U": U160, "rel_gap": rel_gap, "t_net": t_net, "n_fem": n_fem, "t_fem": t_fem,
             "net_curve": net_gap_curve(r_phi, r_psi, W), "fem_curve": fem_gap_curve()})


def net_gap_curve(r_phi: TrainResult, r_psi: TrainResult, W: float) -> dict[str, np.ndarray]:
    """Brecha relativa certificada (GL 160) de cada semilla en cada instantánea vs tiempo por semilla."""
    S = r_phi.losses.shape[0]
    Ls, Us = snapshot_curve("phi", r_phi), snapshot_curve("psi", r_psi)
    t = (np.array(r_phi.snap_seconds) + np.array(r_psi.snap_seconds)) / S
    return {"t": t, "rel_gap": (Us - Ls) / W, "steps": np.array(r_phi.snap_steps)}


def fem_gap_curve(ns: tuple[int, ...] = (8, 12, 16, 24, 32, 48, 64, 96, 128)) -> dict[str, np.ndarray]:
    ts, gs = [], []
    for n in ns:
        s = certified_direct(cases.pb(), n)
        ts.append(s.solve_seconds + s.certify_seconds)
        gs.append(s.bounds.gap_cert)
    W = 0.5 * sum(pb_reference())
    return {"n": np.array(ns), "t": np.array(ts), "rel_gap": np.array(gs) / W}


def run_all(cfg: TrainConfig = TrainConfig(), ref: Ref | None = None) -> tuple[list[Verdict], dict[str, Any]]:
    v5a, d5a = c5a(cfg, ref)
    r_phi, r_psi = _c5b_c6_runs(cfg)
    v5b, d5b = c5b(r_psi, ref)
    v6, d6 = c6(r_phi, r_psi, ref)
    return [v5a, v5b, v6], {"C5a": d5a, "C5b": d5b, "C6": d6, "r_phi": r_phi, "r_psi": r_psi}
