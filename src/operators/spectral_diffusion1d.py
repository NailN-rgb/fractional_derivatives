"""Спектральная степень A_k = -d/dx(k(x) d/dx), нулевые границы.

Коэффициент вычисляется на гранях равномерных ячеек. Дробная степень
берётся после дискретизации, только для внутренних неизвестных.
"""

import numpy as np
from scipy.linalg import eigh_tridiagonal

from ..core.grids import Grid1D
from ..types import Array, CoeffLike


class SpectralDiffusion1D:
    """Генератор -A_{k,h}**(beta/2); diffusion находится внутри степени.

    Собственные векторы хранятся явно: O(N**2) памяти и работы на matvec.
    Предназначен для небольших одномерных задач с фиксированным k(x).
    """

    is_linear = True
    is_time_dependent = False

    def __init__(self, grid: Grid1D, diffusion: CoeffLike, beta: float) -> None:
        if not np.isfinite(beta) or not 1.0 < beta <= 2.0:
            raise ValueError("beta должна лежать в (1, 2]")
        x = np.asarray(grid.x, dtype=float)
        if (x.ndim != 1 or x.size < 3 or not np.all(np.isfinite(x))
                or not np.isfinite(grid.h) or grid.h <= 0
                or not np.allclose(np.diff(x), grid.h, rtol=1e-12, atol=0.0)):
            raise ValueError("требуется равномерная пространственная сетка с внутренними узлами")
        faces = (x[:-1] + x[1:]) / 2
        values = diffusion((faces,)) if callable(diffusion) else diffusion
        k = np.asarray(values, dtype=float)
        if k.ndim == 0:
            k = np.full(faces.shape, float(k))
        if k.shape != faces.shape:
            raise ValueError("коэффициент должен быть скаляром или массивом значений на гранях")
        if not np.all(np.isfinite(k)) or np.any(k <= 0):
            raise ValueError("коэффициент должен быть конечным и положительным на всех гранях")

        self.n_dof = grid.n_dof
        self.beta = beta
        self.base_diagonal = (k[:-1] + k[1:]) / grid.h**2
        self.base_offdiagonal = -k[1:-1] / grid.h**2
        eigenvalues, self.eigenvectors = eigh_tridiagonal(
            self.base_diagonal, self.base_offdiagonal
        )
        if np.any(eigenvalues <= 0):
            raise ValueError("пространственная матрица должна быть положительно определена")
        self.eigenvalues = eigenvalues ** (beta / 2)

    def matvec(self, u: Array, t: float) -> Array:
        u = np.asarray(u, dtype=float)
        if u.shape != (self.n_dof,) or np.any(u[[0, -1]] != 0):
            raise ValueError("спектральный оператор требует вектор с нулевыми границами")
        out = np.zeros(self.n_dof)
        q = self.eigenvectors
        out[1:-1] = -(q @ (self.eigenvalues * (q.T @ u[1:-1])))
        return out
