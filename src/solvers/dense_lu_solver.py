"""Решение (I - c G) u = rhs для плотного генератора G через LU-разложение.

Граничные строки G нулевые, поэтому граничные уравнения имеют вид u = rhs
и ненулевые значения Дирихле передаются через rhs[0], rhs[-1].
Разложение кэшируется по значению c (при постоянном шаге по времени
вычисляется один раз).
"""

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from ..types import Array


class DenseLUSolver:
    def __init__(self, operator) -> None:
        self.op = operator
        self._c: float | None = None
        self._lu = None

    def solve(self, c: float, rhs: Array, u_ref: Array, t: float) -> Array:
        if not np.isfinite(c) or c < 0:
            raise ValueError("сдвиг c должен быть конечным и неотрицательным")
        rhs = np.asarray(rhs, dtype=float)
        if rhs.shape != (self.op.n_dof,):
            raise ValueError("размер правой части не совпадает с числом узлов")
        if self._c != c:
            self._lu = lu_factor(np.eye(self.op.n_dof) - c * self.op.matrix)
            self._c = c
        return lu_solve(self._lu, rhs)
