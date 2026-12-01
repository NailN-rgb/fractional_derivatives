"""Прямоугольная (тензорная) сетка на [x0, x1]×[y0, y1].

Узлы — декартово произведение двух строго возрастающих 1D-осей ``x``
(nx+1 узлов) и ``y`` (ny+1 узлов); шаги могут быть неравномерными.

Нумерация узлов построчная, x меняется быстрее:
    k(i, j) = i + j*(nx+1),   0 ≤ i ≤ nx, 0 ≤ j ≤ ny.
При такой нумерации разностные/МКЭ-матрицы на прямоугольнике имеют вид
A_x⊗I_y + I_x⊗A_y в записи ``np.kron(I_y, A_x) + np.kron(A_y, I_x)``.
Вектор узловых значений u переводится в массив u2[i, j] вызовом
``to_array`` (``u.reshape(shape, order="F")``).

Номера граничных сегментов (обход против часовой стрелки):
1 — низ (y = y0), 2 — право (x = x1), 3 — верх (y = y1), 4 — лево (x = x0).
Угловые узлы принадлежат двум сегментам.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..types import Array, Coords
from .mesh2d import IntArray, Mesh2D

BOTTOM, RIGHT, TOP, LEFT = 1, 2, 3, 4
SIDE_NAMES = {BOTTOM: "bottom", RIGHT: "right", TOP: "top", LEFT: "left"}

SubdomainFn = Callable[[Array, Array], Array]


def _check_axis(name: str, a: Array) -> Array:
    a = np.array(a, dtype=np.float64).reshape(-1)
    if a.size < 2:
        raise ValueError(f"ось {name} должна содержать не менее двух узлов")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"ось {name} содержит nan или inf")
    if not np.all(np.diff(a) > 0):
        raise ValueError(f"узлы оси {name} должны строго возрастать")
    a.setflags(write=False)
    return a


@dataclass(frozen=True, eq=False)
class RectGrid2D:
    x: Array
    y: Array

    def __post_init__(self) -> None:
        object.__setattr__(self, "x", _check_axis("x", self.x))
        object.__setattr__(self, "y", _check_axis("y", self.y))

    # --- размеры ----------------------------------------------------------
    @property
    def nx(self) -> int:
        """Число ячеек по x."""
        return self.x.size - 1

    @property
    def ny(self) -> int:
        return self.y.size - 1

    @property
    def n_dof(self) -> int:
        return self.x.size * self.y.size

    @property
    def n_cells(self) -> int:
        return self.nx * self.ny

    @property
    def shape(self) -> tuple[int, int]:
        """Форма массива узловых значений u2[i, j] (см. ``to_array``)."""
        return (self.x.size, self.y.size)

    @property
    def axes(self) -> tuple[str, str]:
        return ("x", "y")

    @property
    def nodes(self) -> Coords:
        """1D-оси сетки (x, y), по аналогии с Grid1D.nodes."""
        return (self.x, self.y)

    @property
    def coords(self) -> Coords:
        """Координаты всех узлов в глобальной нумерации: (X, Y), длина n_dof."""
        X, Y = np.meshgrid(self.x, self.y, indexing="xy")
        return (X.ravel(), Y.ravel())

    @property
    def hx(self) -> Array:
        return np.diff(self.x)

    @property
    def hy(self) -> Array:
        return np.diff(self.y)

    @property
    def spacing(self) -> tuple[float, float]:
        """Наибольшие шаги по осям (для равномерной сетки — шаги hx, hy)."""
        return (float(self.hx.max()), float(self.hy.max()))

    @property
    def is_uniform(self) -> bool:
        return bool(np.allclose(self.hx, self.hx[0], rtol=1e-12, atol=0)
                    and np.allclose(self.hy, self.hy[0], rtol=1e-12, atol=0))

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return float(self.x[0]), float(self.x[-1]), float(self.y[0]), float(self.y[-1])

    # --- нумерация --------------------------------------------------------
    def index(self, i: int | IntArray, j: int | IntArray) -> int | IntArray:
        """Глобальный номер узла (i, j)."""
        return i + j * self.x.size

    def ij(self, k: int | IntArray) -> tuple[int | IntArray, int | IntArray]:
        """Индексы (i, j) узла с глобальным номером k."""
        return k % self.x.size, k // self.x.size

    def to_array(self, u: Array) -> Array:
        """Вектор длины n_dof → массив формы (nx+1, ny+1), элемент [i, j]."""
        u = np.asarray(u)
        if u.shape != (self.n_dof,):
            raise ValueError(f"ожидается вектор длины {self.n_dof}, получено {u.shape}")
        return u.reshape(self.shape, order="F")

    def from_array(self, u2: Array) -> Array:
        u2 = np.asarray(u2)
        if u2.shape != self.shape:
            raise ValueError(f"ожидается массив формы {self.shape}, получено {u2.shape}")
        return u2.reshape(-1, order="F")

    def side_nodes(self, side: int) -> IntArray:
        """Узлы стороны в порядке обхода против часовой стрелки (с углами)."""
        nx, ny = self.nx, self.ny
        i = np.arange(nx + 1)
        j = np.arange(ny + 1)
        if side == BOTTOM:
            return self.index(i, 0)
        if side == RIGHT:
            return self.index(nx, j)
        if side == TOP:
            return self.index(i[::-1], ny)
        if side == LEFT:
            return self.index(0, j[::-1])
        raise ValueError(f"неизвестная сторона {side}; допустимы 1..4")

    def boundary_nodes(self, side: int | None = None) -> IntArray:
        if side is not None:
            return np.sort(self.side_nodes(side))
        return np.unique(np.concatenate([self.side_nodes(s) for s in SIDE_NAMES]))

    def interior_nodes(self) -> IntArray:
        I, J = np.meshgrid(np.arange(1, self.nx), np.arange(1, self.ny), indexing="xy")
        return np.asarray(self.index(I.ravel(), J.ravel()), dtype=np.int64)

    def boundary_mask(self) -> Array:
        mask = np.zeros(self.n_dof, dtype=bool)
        mask[self.boundary_nodes()] = True
        return mask

    # --- преобразования ---------------------------------------------------
    def refine(self, factor: int = 2) -> RectGrid2D:
        """Равномерное дробление каждой ячейки на factor×factor (вложенная сетка)."""
        return RectGrid2D(x=_refine_axis(self.x, factor), y=_refine_axis(self.y, factor))

    def to_mesh(self, cell_type: str = "quad", *,
                subdomain: SubdomainFn | None = None,
                diagonal: str = "right") -> Mesh2D:
        """Преобразовать в общую сетку ``Mesh2D``.

        Ячейка (i, j) имеет номер i + j*nx и вершины k(i,j), k(i+1,j),
        k(i+1,j+1), k(i,j+1) (против часовой стрелки). ``subdomain(xc, yc)``
        по центрам ячеек возвращает номера подобластей; по умолчанию все — 1.

        При ``cell_type="triangle"`` каждая ячейка делится на треугольники
        (``diagonal``): ``"right"`` — диагональ из левого нижнего угла в правый
        верхний, ``"left"`` — из правого нижнего в левый верхний,
        ``"alternate"`` — направления чередуются в шахматном порядке
        (i+j чётно — ``"right"``), ``"crossed"`` — центр ячейки добавляется
        узлом (номера n_dof + номер ячейки), ячейка делится на 4 треугольника.
        Треугольники ячейки c имеют номера c*m … c*m+m−1 (m = 2 или 4)
        и наследуют её подобласть. Граничные рёбра те же, что у ``"quad"``.
        """
        if cell_type not in ("quad", "triangle"):
            raise ValueError(f"неизвестный тип элемента {cell_type!r}")
        nx, ny = self.nx, self.ny
        I, J = np.meshgrid(np.arange(nx), np.arange(ny), indexing="xy")
        I, J = I.ravel(), J.ravel()
        k00, k10 = self.index(I, J), self.index(I + 1, J)
        k11, k01 = self.index(I + 1, J + 1), self.index(I, J + 1)
        X, Y = self.coords
        points = np.column_stack([X, Y])
        if cell_type == "quad":
            cells = np.column_stack([k00, k10, k11, k01])
            per_cell = 1
        else:
            cells, extra = _split_cells(k00, k10, k11, k01, I, J, diagonal, self.n_dof)
            per_cell = cells.shape[0] // self.n_cells
            if extra:
                centers = np.column_stack([0.5 * (self.x[I] + self.x[I + 1]),
                                           0.5 * (self.y[J] + self.y[J + 1])])
                points = np.vstack([points, centers])
        edges, markers = [], []
        for side in SIDE_NAMES:
            nodes = self.side_nodes(side)
            edges.append(np.column_stack([nodes[:-1], nodes[1:]]))
            markers.append(np.full(nodes.size - 1, side))
        if subdomain is None:
            sub = np.ones(self.n_cells, dtype=np.int64)
        else:
            xc = 0.5 * (self.x[I] + self.x[I + 1])
            yc = 0.5 * (self.y[J] + self.y[J + 1])
            sub = np.broadcast_to(np.asarray(subdomain(xc, yc)), xc.shape).astype(np.int64)
        meta = {"generator": "RectGrid2D", "nx": nx, "ny": ny,
                "bounds": list(self.bounds), "uniform": self.is_uniform,
                "boundary_markers": {str(k): v for k, v in SIDE_NAMES.items()}}
        if cell_type == "triangle":
            meta["diagonal"] = diagonal
        return Mesh2D(
            points=points,
            cells=cells,
            cell_type=cell_type,
            subdomain=np.repeat(sub, per_cell),
            boundary_edges=np.concatenate(edges),
            boundary_marker=np.concatenate(markers),
            metadata=meta,
        )


DIAGONALS = ("right", "left", "alternate", "crossed")


def _split_cells(k00: IntArray, k10: IntArray, k11: IntArray, k01: IntArray,
                 I: IntArray, J: IntArray, diagonal: str,
                 n_nodes: int) -> tuple[IntArray, bool]:
    """Треугольники ячеек (против часовой стрелки) и признак добавления центров."""
    right = np.stack([np.column_stack([k00, k10, k11]),
                      np.column_stack([k00, k11, k01])], axis=1)
    left = np.stack([np.column_stack([k00, k10, k01]),
                     np.column_stack([k10, k11, k01])], axis=1)
    if diagonal == "right":
        return right.reshape(-1, 3), False
    if diagonal == "left":
        return left.reshape(-1, 3), False
    if diagonal == "alternate":
        even = ((I + J) % 2 == 0)[:, None, None]
        return np.where(even, right, left).reshape(-1, 3), False
    if diagonal == "crossed":
        c = n_nodes + np.arange(k00.size)
        tri = np.stack([np.column_stack([k00, k10, c]), np.column_stack([k10, k11, c]),
                        np.column_stack([k11, k01, c]), np.column_stack([k01, k00, c])], axis=1)
        return tri.reshape(-1, 3), True
    raise ValueError(f"неизвестный вариант диагонали {diagonal!r}; допустимы {DIAGONALS}")


def _refine_axis(a: Array, factor: int) -> Array:
    if int(factor) != factor or factor < 1:
        raise ValueError("factor должен быть натуральным числом")
    factor = int(factor)
    s = np.arange(factor) / factor
    inner = (a[:-1, None] + np.diff(a)[:, None] * s[None, :]).ravel()
    return np.append(inner, a[-1])


def uniform_axis(start: float, stop: float, n_cells: int) -> Array:
    if n_cells < 1:
        raise ValueError("n_cells должен быть не меньше 1")
    if not stop > start:
        raise ValueError("требуется stop > start")
    return np.linspace(start, stop, n_cells + 1)


def geometric_axis(start: float, stop: float, n_cells: int, ratio: float,
                   *, symmetric: bool = False) -> Array:
    """Ось со сгущением: шаги образуют геометрическую прогрессию.

    ``ratio`` — отношение последнего шага к первому (ratio<1 сгущает узлы
    к ``stop``, ratio>1 — к ``start``, ratio=1 даёт равномерную ось).
    При ``symmetric=True`` прогрессия строится от обоих концов к середине,
    и ``ratio`` — отношение среднего шага к крайнему.
    """
    if n_cells < 1:
        raise ValueError("n_cells должен быть не меньше 1")
    if not stop > start:
        raise ValueError("требуется stop > start")
    if not ratio > 0:
        raise ValueError("ratio должен быть положительным")
    if symmetric:
        half = n_cells // 2
        if half == 0:
            return uniform_axis(start, stop, n_cells)
        steps = _geometric_steps(half, ratio)
        mid = [] if n_cells % 2 == 0 else [steps[-1]]
        steps = np.concatenate([steps, mid, steps[::-1]])
    else:
        steps = _geometric_steps(n_cells, ratio)
    nodes = np.concatenate([[0.0], np.cumsum(steps)])
    nodes = start + (stop - start) * nodes / nodes[-1]
    nodes[-1] = stop
    return nodes


def _geometric_steps(n: int, ratio: float) -> Array:
    if n == 1:
        return np.ones(1)
    q = ratio ** (1.0 / (n - 1))
    return q ** np.arange(n)


def rectangle(lx: float, ly: float, nx: int, ny: int, *,
              origin: tuple[float, float] = (0.0, 0.0)) -> RectGrid2D:
    """Равномерная сетка nx×ny ячеек на [x0, x0+lx]×[y0, y0+ly]."""
    x0, y0 = origin
    return RectGrid2D(x=uniform_axis(x0, x0 + lx, nx), y=uniform_axis(y0, y0 + ly, ny))


def from_axes(x: Array, y: Array) -> RectGrid2D:
    return RectGrid2D(x=x, y=y)
