"""Решение (I + c A_{k,h}**(beta/2)) u = rhs через спектр оператора."""

import numpy as np

from ..operators.spectral_diffusion1d import SpectralDiffusion1D
from ..types import Array


class SpectralSolver:
    def __init__(self, operator: SpectralDiffusion1D) -> None:
        self.op = operator

    def solve(self, c: float, rhs: Array, u_ref: Array, t: float) -> Array:
        if not np.isfinite(c) or c < 0:
            raise ValueError("сдвиг c должен быть конечным и неотрицательным")
        rhs = np.asarray(rhs, dtype=float)
        if rhs.shape != (self.op.n_dof,) or np.any(rhs[[0, -1]] != 0):
            raise ValueError("спектральный решатель требует нулевые условия Дирихле")
        q = self.op.eigenvectors
        out = np.zeros(self.op.n_dof)
        out[1:-1] = q @ ((q.T @ rhs[1:-1]) / (1 + c * self.op.eigenvalues))
        return out
