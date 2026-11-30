"""Mantenimiento: antepone `r` a los literales triple-comilla que contienen barras invertidas (LaTeX)."""
from __future__ import annotations

import io
import sys
import tokenize
from pathlib import Path


def fix(text: str) -> str:
    lines = text.splitlines(keepends=True)
    offsets = [0]
    for ln in lines:
        offsets.append(offsets[-1] + len(ln))
    edits: list[int] = []
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type == tokenize.STRING and tok.string.startswith('"""') and "\\" in tok.string:
            edits.append(offsets[tok.start[0] - 1] + tok.start[1])
    for pos in reversed(edits):
        text = text[:pos] + "r" + text[pos:]
    return text


if __name__ == "__main__":
    for root in sys.argv[1:]:
        for p in Path(root).rglob("*.py"):
            s = p.read_text(encoding="utf-8")
            t = fix(s)
            if t != s:
                p.write_text(t, encoding="utf-8")
                print("fixed", p)
