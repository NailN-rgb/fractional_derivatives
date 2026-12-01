"""Двумерная сетка: узлы, элементы, подобласти и граничные рёбра.

Структура данных повторяет кодировку сетки из пособия Р. З. Даутова
(MKE-2D-all.pdf, п. 1.6.2 и 1.7.4):

* ``points``  — матрица координат узлов ``p`` размера N×2;
* ``cells``   — матрица связности ``t`` размера NT×3 (треугольники) или
  NT×4 (четырёхугольники); вершины каждого элемента перечислены
  против часовой стрелки по единому правилу;
* ``subdomain`` — номер подобласти каждого элемента (``sdl``);
* ``boundary_edges``/``boundary_marker`` — граничные рёбра ``be[:, 0:2]``
  и номера граничных сегментов ``be[:, 2]``. Ребро (i, j) ориентировано
  так, что при движении от i к j область остаётся слева.

Отличие от пособия: тип краевого условия (``be[:, 3]``) в сетке не хранится.
Сетка описывает только геометрию; тип условия на сегменте — часть задачи.
Нумерация узлов и элементов в массивах начинается с нуля.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from ..types import Array, Coords

IntArray = NDArray[np.int64]
CellType = Literal["triangle", "quad"]

VERTICES_PER_CELL: dict[str, int] = {"triangle": 3, "quad": 4}


class MeshError(ValueError):
    """Сетка не прошла проверку согласованности."""


@dataclass(frozen=True, slots=True)
class MeshQuality:
    """Геометрические характеристики сетки.

    h_max, h_min — наибольший и наименьший диаметр элемента (наибольшее
    расстояние между его вершинами); min_angle, max_angle — экстремальные
    внутренние углы элементов в градусах; max_edge_ratio — наибольшее по
    элементам отношение длин самого длинного и самого короткого рёбер.
    """

    h_max: float
    h_min: float
    min_angle: float
    max_angle: float
    max_edge_ratio: float


@dataclass(frozen=True, eq=False)
class Mesh2D:
    points: Array
    cells: IntArray
    cell_type: CellType
    subdomain: IntArray
    boundary_edges: IntArray
    boundary_marker: IntArray
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.cell_type not in VERTICES_PER_CELL:
            raise MeshError(f"неизвестный тип элемента {self.cell_type!r}")
        k = VERTICES_PER_CELL[self.cell_type]
        points = np.array(self.points, dtype=np.float64)
        cells = np.array(self.cells, dtype=np.int64)
        edges = np.array(self.boundary_edges, dtype=np.int64).reshape(-1, 2)
        sub = np.array(self.subdomain, dtype=np.int64).reshape(-1)
        marker = np.array(self.boundary_marker, dtype=np.int64).reshape(-1)
        if points.ndim != 2 or points.shape[1] != 2:
            raise MeshError("points должен иметь форму (N, 2)")
        if cells.ndim != 2 or cells.shape[1] != k:
            raise MeshError(f"cells для {self.cell_type} должен иметь форму (NT, {k})")
        if sub.size != cells.shape[0]:
            raise MeshError("длина subdomain должна совпадать с числом элементов")
        if marker.size != edges.shape[0]:
            raise MeshError("длина boundary_marker должна совпадать с числом граничных рёбер")
        for name, arr in (("points", points), ("cells", cells), ("subdomain", sub),
                          ("boundary_edges", edges), ("boundary_marker", marker)):
            arr.setflags(write=False)
            object.__setattr__(self, name, arr)
        object.__setattr__(self, "metadata", dict(self.metadata))

    # --- размеры и координаты -------------------------------------------
    @property
    def n_nodes(self) -> int:
        return self.points.shape[0]

    @property
    def n_cells(self) -> int:
        return self.cells.shape[0]

    @property
    def n_dof(self) -> int:
        """Число узловых неизвестных для линейных (P1/Q1) элементов."""
        return self.n_nodes

    @property
    def vertices_per_cell(self) -> int:
        return VERTICES_PER_CELL[self.cell_type]

    @property
    def coords(self) -> Coords:
        """Координаты узлов в виде (x, y), как ожидают функции данных задачи."""
        return (self.points[:, 0], self.points[:, 1])

    @property
    def bounding_box(self) -> tuple[float, float, float, float]:
        lo = self.points.min(axis=0)
        hi = self.points.max(axis=0)
        return float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1])

    # --- рёбра ------------------------------------------------------------
    def _local_edges(self) -> IntArray:
        """Направленные рёбра элементов, форма (NT, k, 2), обход против ч. с."""
        nxt = np.roll(self.cells, -1, axis=1)
        return np.stack([self.cells, nxt], axis=2)

    def edges(self) -> tuple[IntArray, IntArray, IntArray]:
        """Уникальные неориентированные рёбра.

        Возвращает (edges, cell_edges, counts): edges — массив (NE, 2)
        с упорядоченными номерами вершин, cell_edges — (NT, k) номера рёбер
        элементов, counts — число элементов, содержащих каждое ребро.
        """
        local = self._local_edges().reshape(-1, 2)
        undirected = np.sort(local, axis=1)
        uniq, inverse, counts = np.unique(undirected, axis=0,
                                          return_inverse=True, return_counts=True)
        return uniq, inverse.reshape(self.n_cells, -1), counts

    def boundary_nodes(self, marker: int | None = None) -> IntArray:
        """Номера узлов на границе (или на сегменте с данным номером)."""
        edges = self.boundary_edges
        if marker is not None:
            edges = edges[self.boundary_marker == marker]
        return np.unique(edges)

    def interior_nodes(self) -> IntArray:
        mask = np.ones(self.n_nodes, dtype=bool)
        mask[self.boundary_nodes()] = False
        return np.flatnonzero(mask)

    # --- геометрия --------------------------------------------------------
    def signed_cell_areas(self) -> Array:
        """Ориентированные площади по формуле шнурования (> 0 для обхода против ч. с.).

        Координаты берутся относительно первой вершины элемента: в абсолютных
        координатах при сдвиге области далеко от начала (|x| ≫ h) формула
        теряет точность из-за вычитания близких больших чисел.
        """
        xy = self.points[self.cells]                     # (NT, k, 2)
        xy = xy - xy[:, :1, :]
        x, y = xy[..., 0], xy[..., 1]
        xn, yn = np.roll(x, -1, axis=1), np.roll(y, -1, axis=1)
        return 0.5 * np.sum(x * yn - xn * y, axis=1)

    def cell_areas(self) -> Array:
        return np.abs(self.signed_cell_areas())

    def area(self) -> float:
        return float(np.sum(self.cell_areas()))

    def cell_centroids(self) -> Array:
        """Центры тяжести элементов (для многоугольника — центр тяжести площади)."""
        xy = self.points[self.cells]
        origin = xy[:, 0, :]
        xy = xy - origin[:, None, :]                     # локальные координаты (см. выше)
        x, y = xy[..., 0], xy[..., 1]
        xn, yn = np.roll(x, -1, axis=1), np.roll(y, -1, axis=1)
        cross = x * yn - xn * y
        a = 0.5 * np.sum(cross, axis=1)
        cx = np.sum((x + xn) * cross, axis=1) / (6.0 * a)
        cy = np.sum((y + yn) * cross, axis=1) / (6.0 * a)
        return origin + np.column_stack([cx, cy])

    def boundary_edge_lengths(self) -> Array:
        d = self.points[self.boundary_edges[:, 1]] - self.points[self.boundary_edges[:, 0]]
        return np.hypot(d[:, 0], d[:, 1])

    def boundary_length(self, marker: int | None = None) -> float:
        lengths = self.boundary_edge_lengths()
        if marker is not None:
            lengths = lengths[self.boundary_marker == marker]
        return float(np.sum(lengths))

    def euler_characteristic(self) -> int:
        """V − E + F. Для связной области с m отверстиями равно 1 − m."""
        edges, _, _ = self.edges()
        return int(self.n_nodes - edges.shape[0] + self.n_cells)

    def cell_diameters(self) -> Array:
        xy = self.points[self.cells]
        diff = xy[:, :, None, :] - xy[:, None, :, :]
        return np.sqrt(np.max(np.sum(diff**2, axis=-1), axis=(1, 2)))

    def quality(self) -> MeshQuality:
        xy = self.points[self.cells]
        prev = np.roll(xy, 1, axis=1) - xy
        nxt = np.roll(xy, -1, axis=1) - xy
        cos = np.sum(prev * nxt, axis=-1) / (
            np.linalg.norm(prev, axis=-1) * np.linalg.norm(nxt, axis=-1))
        angles = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
        lengths = np.linalg.norm(nxt, axis=-1)
        diam = self.cell_diameters()
        return MeshQuality(
            h_max=float(diam.max()),
            h_min=float(diam.min()),
            min_angle=float(angles.min()),
            max_angle=float(angles.max()),
            max_edge_ratio=float(np.max(lengths.max(axis=1) / lengths.min(axis=1))),
        )

    # --- проверки ---------------------------------------------------------
    def check(self, *, duplicate_tol: float = 1e-12) -> list[str]:
        """Список нарушений согласованности (пустой, если сетка корректна).

        Проверяются: конечность координат, допустимость номеров, отсутствие
        повторных вершин в элементе, положительная ориентация (и выпуклость
        для четырёхугольников), совпадающие и неиспользуемые узлы,
        принадлежность каждого ребра не более чем двум элементам с
        противоположной ориентацией, совпадение граничных рёбер с рёбрами,
        принадлежащими ровно одному элементу, и их ориентация.
        ``duplicate_tol`` — допуск совпадения узлов относительно размера области.
        """
        problems: list[str] = []
        n = self.n_nodes
        if self.n_cells == 0:
            return ["сетка не содержит элементов"]
        if not np.all(np.isfinite(self.points)):
            problems.append("координаты узлов содержат nan или inf")
        for name, arr in (("cells", self.cells), ("boundary_edges", self.boundary_edges)):
            if arr.size and (arr.min() < 0 or arr.max() >= n):
                problems.append(f"{name} содержит номера узлов вне диапазона [0, {n})")
        if problems:
            return problems

        srt = np.sort(self.cells, axis=1)
        if np.any(srt[:, 1:] == srt[:, :-1]):
            problems.append("элемент содержит повторяющуюся вершину")

        # Ориентация: для треугольника — знак площади; для четырёхугольника
        # требуется положительный поворот в каждой вершине (строгая выпуклость).
        xy = self.points[self.cells]
        e_in = xy - np.roll(xy, 1, axis=1)
        e_out = np.roll(xy, -1, axis=1) - xy
        turn = e_in[..., 0] * e_out[..., 1] - e_in[..., 1] * e_out[..., 0]
        scale = max(np.ptp(self.points[:, 0]), np.ptp(self.points[:, 1]), 1e-300)
        bad = np.flatnonzero(np.any(turn <= 1e-14 * scale**2, axis=1))
        if bad.size:
            kind = "не ориентированы против часовой стрелки или вырождены"
            if self.cell_type == "quad":
                kind = "не ориентированы против часовой стрелки, вырождены или невыпуклы"
            problems.append(f"элементы {bad[:10].tolist()} {kind}")

        used = np.zeros(n, dtype=bool)
        used[self.cells.ravel()] = True
        if not used.all():
            problems.append(f"неиспользуемые узлы: {np.flatnonzero(~used)[:10].tolist()}")

        pairs = cKDTree(self.points).query_pairs(duplicate_tol * scale)
        if pairs:
            problems.append(f"есть совпадающие узлы: {sorted(pairs)[:5]}")

        local = self._local_edges().reshape(-1, 2)
        undirected = np.sort(local, axis=1)
        uniq, inverse, counts = np.unique(undirected, axis=0,
                                          return_inverse=True, return_counts=True)
        if np.any(counts > 2):
            problems.append("ребро принадлежит более чем двум элементам")
        # Внутреннее ребро должно проходиться соседями в противоположных направлениях.
        forward = (local[:, 0] < local[:, 1]).astype(np.int64)
        fsum = np.bincount(inverse, weights=forward, minlength=uniq.shape[0])
        if np.any((counts == 2) & (fsum != 1)):
            problems.append("соседние элементы ориентированы несогласованно")

        free = local[counts[inverse] == 1]               # направленные граничные рёбра
        given = self.boundary_edges
        if given.shape[0] != free.shape[0]:
            problems.append(
                f"число граничных рёбер {given.shape[0]} не совпадает с числом рёбер, "
                f"принадлежащих одному элементу ({free.shape[0]})")
        else:
            a = {tuple(e) for e in free.tolist()}
            b = {tuple(e) for e in given.tolist()}
            if a != b:
                if {tuple(sorted(e)) for e in a} == {tuple(sorted(e)) for e in b}:
                    problems.append("граничные рёбра ориентированы так, что область справа")
                else:
                    problems.append("граничные рёбра не совпадают с границей элементов")
        return problems

    def validate(self, **kwargs: Any) -> Mesh2D:
        problems = self.check(**kwargs)
        if problems:
            raise MeshError("; ".join(problems))
        return self

    def summary(self) -> str:
        q = self.quality()
        return (f"Mesh2D({self.cell_type}): узлов {self.n_nodes}, элементов {self.n_cells}, "
                f"граничных рёбер {self.boundary_edges.shape[0]}, площадь {self.area():.6g}, "
                f"h_max {q.h_max:.4g}, мин. угол {q.min_angle:.3g}°")


def boundary_from_cells(cells: IntArray) -> IntArray:
    """Ориентированные граничные рёбра (область слева) по матрице связности."""
    cells = np.asarray(cells, dtype=np.int64)
    local = np.stack([cells, np.roll(cells, -1, axis=1)], axis=2).reshape(-1, 2)
    _, inverse, counts = np.unique(np.sort(local, axis=1), axis=0,
                                   return_inverse=True, return_counts=True)
    return local[counts[inverse] == 1]
