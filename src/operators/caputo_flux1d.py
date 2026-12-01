"""Дробная диффузия с потоком Капуто: d/dx( k(x) [p D_{0+}^g u - (1-p) D_{L-}^g u] ).

Здесь g = beta - 1 из (0, 1], D_{0+}^g и D_{L-}^g -- левая и правая
производные Капуто на [0, L]. Схема конечных объёмов на равномерной сетке:
поток вычисляется в серединах ячеек x_{i+1/2} при кусочно-линейной u,
интеграл с ядром (x - xi)^(-g) берётся точно (пространственный аналог L1).
При beta = 2 оператор совпадает с трёхточечной схемой d/dx(k du/dx).
"""

from math import gamma

import numpy as np

from ..core.grids import Grid1D
from ..types import Array, CoeffLike


def caputo_face_weights(order: float, n_cells: int) -> Array:
    """Веса w_m, m = 0..n_cells-1, для потока на грани x_{i+1/2}.

    w_0 = (1/2)^(1-g), w_m = (m+1/2)^(1-g) - (m-1/2)^(1-g).
    """
    if not 0.0 < order <= 1.0:
        raise ValueError("порядок потока g должен лежать в (0, 1]")
    m = np.arange(n_cells, dtype=float)
    e = 1.0 - order
    w = (m + 0.5) ** e - np.abs(m - 0.5) ** e
    w[0] = 0.5 ** e
    return w


class CaputoFluxDiffusion1D:
    """Генератор G: D_t^alpha u = G u + f, плотная матрица (n_dof x n_dof).

    Граничные строки нулевые: значения Дирихле хранятся в u[0], u[-1]
    и входят во внутренние строки через потоки (как в Laplace1D).
    """

    is_linear = True
    is_time_dependent = False

    def __init__(self, grid: Grid1D, diffusion: CoeffLike, beta: float,
                 skew: float = 0.5) -> None:
        if not np.isfinite(beta) or not 1.0 < beta <= 2.0:
            raise ValueError("beta должна лежать в (1, 2]")
        if not np.isfinite(skew) or not 0.0 <= skew <= 1.0:
            raise ValueError("параметр асимметрии p должен лежать в [0, 1]")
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

        self.grid = grid
        self.n_dof = grid.n_dof
        self.beta = beta
        self.order = beta - 1.0
        self.skew = skew
        self.k_faces = k
        self.flux_matrix = self._flux_matrix()
        h = grid.h
        matrix = np.zeros((self.n_dof, self.n_dof))
        matrix[1:-1] = (self.flux_matrix[1:] - self.flux_matrix[:-1]) / h
        self.matrix = matrix

    def _flux_matrix(self) -> Array:
        """F: Q = F u, Q_{i+1/2} = k_{i+1/2}[p D+ u - (1-p) D- u](x_{i+1/2})."""
        n_cells = self.n_dof - 1
        h, g, p = self.grid.h, self.order, self.skew
        w = caputo_face_weights(g, n_cells)
        idx = np.arange(n_cells)
        lag = idx[:, None] - idx[None, :]           # i - j
        weights = np.where(lag >= 0, p * w[np.clip(lag, 0, None)], 0.0)
        weights += np.where(lag <= 0, (1 - p) * w[np.clip(-lag, 0, None)], 0.0)
        difference = np.diff(np.eye(self.n_dof), axis=0)   # (u_{j+1} - u_j)
        scale = h ** (-g) / gamma(2.0 - g)
        return (self.k_faces * scale)[:, None] * (weights @ difference)

    def flux(self, u: Array) -> Array:
        """Дискретный поток Q_{i+1/2} = -q (знак: D_t u = dQ/dx + f)."""
        return self.flux_matrix @ np.asarray(u, dtype=float)

    def matvec(self, u: Array, t: float) -> Array:
        u = np.asarray(u, dtype=float)
        if u.shape != (self.n_dof,):
            raise ValueError("размер вектора не совпадает с числом узлов")
        return self.matrix @ u
