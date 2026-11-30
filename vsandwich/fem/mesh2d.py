r"""Malla uniforme de $n\times n$ cuadrados de lado $h=1/n$ en $[0,1]^2$.

Nodo global $(i,j)\mapsto i(n+1)+j$ ($i$ en $x$). Elemento $e=i\,n+j$ con nodos locales en orden
antihorario: $(i,j),(i+1,j),(i+1,j+1),(i,j+1)$, que corresponden a las funciones Q1
$(1-s)(1-t),\ s(1-t),\ st,\ (1-s)t$ de `assemble2d.shape_q1`.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import NDArray

from ..problems.boundary import Side


@dataclass(frozen=True)
class Mesh2D:
    n: int

    @property
    def h(self) -> float:
        return 1.0 / self.n

    @property
    def n_nodes(self) -> int:
        return (self.n + 1) ** 2

    @property
    def n_elems(self) -> int:
        return self.n * self.n

    def node(self, i: NDArray | int, j: NDArray | int) -> NDArray:
        return np.asarray(i) * (self.n + 1) + np.asarray(j)

    @cached_property
    def conn(self) -> NDArray[np.int64]:
        i, j = np.divmod(np.arange(self.n_elems), self.n)
        return np.stack([self.node(i, j), self.node(i + 1, j), self.node(i + 1, j + 1), self.node(i, j + 1)], -1)

    @cached_property
    def xy(self) -> tuple[NDArray, NDArray]:
        i, j = np.divmod(np.arange(self.n_nodes), self.n + 1)
        return i * self.h, j * self.h

    def side_nodes(self, side: Side) -> NDArray[np.int64]:
        """Nodos del lado en el sentido de la tangente antihoraria (n+1 nodos)."""
        k = np.arange(self.n + 1)
        n = self.n
        return {"bottom": self.node(k, 0), "right": self.node(n, k),
                "top": self.node(n - k, n), "left": self.node(0, n - k)}[side]
