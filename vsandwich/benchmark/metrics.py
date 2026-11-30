r"""Veredictos de afirmaciones (Sec. 4) y medidas auxiliares.

Un `Verdict` registra (ID, afirmación, medida, umbral, APROBADA/REFUTADA). Los umbrales se copian
literalmente del plan y no se modifican después de medir. `VerdictLog` es un registro inmutable
(cada `add` devuelve uno nuevo) para la tabla final del notebook.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Verdict:
    id: str
    claim: str
    measure: str
    threshold: str
    passed: bool
    data: dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return "APROBADA" if self.passed else "REFUTADA"


@dataclass(frozen=True)
class VerdictLog:
    items: tuple[Verdict, ...] = ()

    def add(self, *v: Verdict) -> VerdictLog:
        return VerdictLog(self.items + v)

    def table(self):  # pandas solo al presentar
        import pandas as pd
        return pd.DataFrame([{"ID": v.id, "Afirmación": v.claim, "Medida": v.measure, "Umbral": v.threshold,
                              "Veredicto": v.label} for v in self.items])


def _jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        o = o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None  # JSON estricto: NaN/inf -> null
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    return o


def save_verdicts(path: Path, verdicts: list[Verdict], meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable({"schema": "verdicts/1", "meta": meta,
                                          "verdicts": [asdict(v) | {"label": v.label} for v in verdicts]}), indent=2),
                    encoding="utf-8")
