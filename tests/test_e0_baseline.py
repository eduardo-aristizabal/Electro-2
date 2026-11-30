"""E0: el oráculo de regresión v1.0 está congelado y reproduce la Tabla A.3 / A.4 de la propuesta."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

BASELINE = Path(__file__).parent / "data" / "baseline_v1.json"

# Tabla A.3 de la propuesta (6 decimales impresos => tolerancia de redondeo 5e-7).
TABLE_A3 = {16: (0.655897, 0.671902), 32: (0.663615, 0.667621), 64: (0.665572, 0.666578), 128: (0.666063, 0.666315)}
# Tabla A.4: iteraciones hasta brecha <= tau * suelo, n = 64.
TABLE_A4 = {(5.0, "CG"): (55, 76, 132), (5.0, "PCG-Jacobi"): (37, 49, 117),
            (50.0, "CG"): (170, 203, 244), (50.0, "PCG-Jacobi"): (54, 62, 79)}


@pytest.fixture(scope="module")
def baseline() -> dict:
    return json.loads(BASELINE.read_text(encoding="utf-8"))


def test_baseline_schema(baseline: dict) -> None:
    assert baseline["schema"] == "baseline_v1/1"
    assert baseline["quadrature"] == {"solve_order": 6, "certify_order": 12}


@pytest.mark.parametrize("n", sorted(TABLE_A3))
def test_table_a3_reproduced(baseline: dict, n: int) -> None:
    row = next(r for r in baseline["table_A3"] if r["n"] == n)
    L0, U0 = TABLE_A3[n]
    assert abs(row["L"] - L0) <= 5e-7 and abs(row["U"] - U0) <= 5e-7
    assert row["L"] <= 0.666227 <= row["U"]


def test_table_a4_reproduced(baseline: dict) -> None:
    for row in baseline["table_A4"]:
        its = row["iters_to_tau_floor"]
        assert (its["10.0"], its["3.0"], its["1.2"]) == TABLE_A4[(row["eps_max"], row["method"])]
