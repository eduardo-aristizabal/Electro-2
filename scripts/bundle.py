"""Genera vsandwich2_codigo.md: bundle reconstruible (formato `### FILE:` de v1.0 + unpack.py).

    python scripts/bundle.py --out vsandwich2_codigo.md [--version 2.0.0]
"""
from __future__ import annotations

import argparse
import datetime as dt
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = ("pyproject.toml", "README.md", "scripts/*.py", "scripts/*.sh", "vsandwich/**/*.py", "tests/*.py",
            "tests/data/*.json", "notebook/*.py", "results/*.json")
LANG = {".py": "python", ".toml": "toml", ".sh": "bash", ".json": "json", ".md": "markdown"}
FENCE = "`" * 4
UNPACK = '''import re, sys
from pathlib import Path
bundle = Path(sys.argv[1]).read_text(encoding="utf-8")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "vsandwich2")
pat = re.compile(r"### FILE: (\\S+)\\n`{4}[a-z]*\\n(.*?)\\n`{4}", re.S)
n = 0
for rel, body in pat.findall(bundle):
    p = out / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(body + "\\n", encoding="utf-8")
    n += 1
print(f"{n} archivos escritos en {out}")'''


def files() -> list[Path]:
    seen: dict[Path, None] = {}
    for pat in PATTERNS:
        for p in sorted(ROOT.glob(pat)):
            if "__pycache__" not in p.parts and p.is_file() and p.name != "sandwich.py":  # el notebook se genera
                seen[p] = None
    return list(seen)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "vsandwich2_codigo.md")
    ap.add_argument("--version", default="2.0.0.dev0")
    ap.add_argument("--tests", default="")
    a = ap.parse_args()
    fs = files()
    head = [f"# Código del proyecto `vsandwich` v2 (bundle reconstruible)", "",
            f"**Versión:** {a.version} · **Fecha:** {dt.date.today().isoformat()} · **Archivos:** {len(fs)}"
            + (f" · **Tests:** {a.tests}" if a.tests else ""), "",
            "## Cómo reconstruir", "",
            "1. Copia el bloque `unpack.py` a un archivo y ejecuta `python unpack.py vsandwich2_codigo.md vsandwich2`.",
            "2. `cd vsandwich2 && bash scripts/setup_env.sh && source .venv/bin/activate`",
            "3. `python scripts/make_reference.py` (si falta `tests/data/pb_reference.json`) y `bash scripts/run_tests.sh`.", "",
            "## unpack.py", "", FENCE + "python", UNPACK, FENCE, "", "## Archivos", ""]
    body = []
    for p in fs:
        rel = p.relative_to(ROOT).as_posix()
        text = p.read_text(encoding="utf-8").rstrip("\n")
        assert FENCE not in text, rel
        body += [f"### FILE: {rel}", FENCE + LANG.get(p.suffix, ""), text, FENCE, ""]
    a.out.write_text("\n".join(head + body), encoding="utf-8")
    print(f"{len(fs)} archivos -> {a.out} ({a.out.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
