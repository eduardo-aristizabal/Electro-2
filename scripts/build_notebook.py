"""Ensambla notebook/sandwich.py (formato percent): cabecera + celdas plegadas que escriben el paquete + cuerpo.

    python scripts/build_notebook.py && jupytext --to ipynb notebook/sandwich.py
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HIDDEN = '# %% jupyter={"source_hidden": true} tags=["paquete"]'


def package_cells() -> list[str]:
    cells = []
    for p in sorted((ROOT / "vsandwich").rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        rel = p.relative_to(ROOT).as_posix()
        text = p.read_text(encoding="utf-8")
        assert "'''" not in text and not text.rstrip().endswith("\\"), rel
        cells.append(f"{HIDDEN}\n_w({rel!r}, r'''{text}''')\n")
    return cells


def main() -> None:
    head = (ROOT / "notebook" / "header.py").read_text(encoding="utf-8").rstrip() + "\n\n"
    body = (ROOT / "notebook" / "body.py").read_text(encoding="utf-8")
    out = ROOT / "notebook" / "sandwich.py"
    out.write_text(head + "\n".join(package_cells()) + "\n" + body, encoding="utf-8")
    print(f"{out} ({out.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
