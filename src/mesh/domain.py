"""Описание многоугольной области для неструктурированной триангуляции.

Область задаётся планарным графом (PSLG): вершинами, отрезками-сегментами
с номерами (``segment_markers``), точками внутри отверстий и точками-метками
подобластей. Аналог геометрии pde toolbox из пособия Даутова (п. 1.7.7),
но только с прямолинейными сегментами: криволинейная граница заменяется
ломаной (см. ``circle_points``).

Номера граничных сегментов должны быть положительными; номер 0
зарезервирован для внутренних границ раздела подобластей.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np

from ..types import Array
from .mesh2d import IntArray, MeshError

CLOSE_TOL = 1e-12


def _closed_polygon(points: Array) -> Array:
    """Вершины многоугольника без повторённой замыкающей вершины.

    Последняя вершина отбрасывается, если она совпадает с первой с допуском
    max(CLOSE_TOL·размер многоугольника, 8·eps·max|координата|): первая часть
    задаётся размером многоугольника, а не абсолютными координатами (результат
    не зависит от сдвига области), вторая — разрешением float при больших
    координатах (точки, различающиеся на несколько ulp, неразличимы).
    """
    pts = np.array(points, dtype=np.float64).reshape(-1, 2)
    if not np.all(np.isfinite(pts)):
        raise MeshError("вершины многоугольника содержат nan или inf")
    if pts.shape[0] >= 2:
        scale = max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1])))
        tol = max(CLOSE_TOL * scale, 8 * np.finfo(np.float64).eps * float(np.max(np.abs(pts))))
        if np.max(np.abs(pts[0] - pts[-1])) <= tol:
            pts = pts[:-1]
    if pts.shape[0] < 3:
        raise MeshError("многоугольник должен иметь не менее трёх вершин")
    return pts


def polygon_area(points: Array) -> float:
    """Ориентированная площадь (> 0 при обходе против часовой стрелки)."""
    pts = _closed_polygon(points)
    pts = pts - pts[0]                     # локальные координаты: точность при сдвиге
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def circle_points(center: tuple[float, float], radius: float, n: int,
                  *, start_angle: float = 0.0) -> Array:
    """n вершин правильного многоугольника, вписанного в окружность (против ч. с.)."""
    if n < 3:
        raise ValueError("n должно быть не меньше 3")
    phi = start_angle + 2 * np.pi * np.arange(n) / n
    return np.column_stack([center[0] + radius * np.cos(phi),
                            center[1] + radius * np.sin(phi)])


def _markers(n: int, markers: int | Sequence[int] | None, first: int) -> IntArray:
    if markers is None:
        return first + np.arange(n, dtype=np.int64)
    arr = np.broadcast_to(np.asarray(markers, dtype=np.int64), (n,)).copy()
    return arr


@dataclass(frozen=True, eq=False)
class PlanarDomain:
    vertices: Array
    segments: IntArray
    segment_markers: IntArray
    hole_points: Array = field(default_factory=lambda: np.zeros((0, 2)))
    regions: Array = field(default_factory=lambda: np.zeros((0, 3)))   # x, y, номер

    def __post_init__(self) -> None:
        v = np.array(self.vertices, dtype=np.float64).reshape(-1, 2)
        s = np.array(self.segments, dtype=np.int64).reshape(-1, 2)
        m = np.array(self.segment_markers, dtype=np.int64).reshape(-1)
        h = np.array(self.hole_points, dtype=np.float64).reshape(-1, 2)
        r = np.array(self.regions, dtype=np.float64).reshape(-1, 3)
        if m.size != s.shape[0]:
            raise MeshError("число номеров сегментов не совпадает с числом сегментов")
        if s.size and (s.min() < 0 or s.max() >= v.shape[0]):
            raise MeshError("сегмент ссылается на несуществующую вершину")
        if np.any(m < 0):
            raise MeshError("номера сегментов должны быть неотрицательными")
        if r.size and np.any((r[:, 2] < 1) | (r[:, 2] != np.round(r[:, 2]))):
            raise MeshError("номера подобластей должны быть натуральными числами")
        for name, arr in (("vertices", v), ("segments", s), ("segment_markers", m),
                          ("hole_points", h), ("regions", r)):
            arr.setflags(write=False)
            object.__setattr__(self, name, arr)

    # --- построение -------------------------------------------------------
    @classmethod
    def polygon(cls, points: Array, markers: int | Sequence[int] | None = None) -> PlanarDomain:
        """Многоугольник; сторона k идёт от вершины k к k+1.

        По умолчанию стороны получают номера 1, 2, …; ``markers`` — один номер
        для всех сторон или список номеров сторон.
        """
        pts = _closed_polygon(points)
        if polygon_area(pts) < 0:
            raise MeshError("вершины внешней границы должны идти против часовой стрелки")
        n = pts.shape[0]
        mk = _markers(n, markers, 1)
        if np.any(mk < 1):
            raise MeshError("номера граничных сегментов должны быть положительными")
        seg = np.column_stack([np.arange(n), (np.arange(n) + 1) % n])
        return cls(vertices=pts, segments=seg, segment_markers=mk)

    @classmethod
    def rectangle(cls, x0: float, x1: float, y0: float, y1: float) -> PlanarDomain:
        """Прямоугольник с номерами сторон как у RectGrid2D: 1 низ, 2 право, 3 верх, 4 лево."""
        return cls.polygon([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], [1, 2, 3, 4])

    def _append(self, pts: Array, markers: IntArray, closed: bool) -> tuple[Array, IntArray, IntArray]:
        n0, n = self.vertices.shape[0], pts.shape[0]
        idx = n0 + np.arange(n)
        seg = np.column_stack([idx, np.roll(idx, -1)]) if closed else np.column_stack([idx[:-1], idx[1:]])
        return (np.vstack([self.vertices, pts]), np.vstack([self.segments, seg]),
                np.concatenate([self.segment_markers, markers]))

    def with_hole(self, points: Array, marker: int | Sequence[int] = 0,
                  hole_point: tuple[float, float] | None = None) -> PlanarDomain:
        """Добавить отверстие-многоугольник.

        ``marker`` — номер(а) сегментов его границы (>0 для граничного условия).
        ``hole_point`` — точка внутри отверстия; по умолчанию — центр тяжести
        многоугольника (годится для выпуклого отверстия).
        """
        pts = _closed_polygon(points)
        mk = _markers(pts.shape[0], marker, 1)
        if np.any(mk < 1):
            raise MeshError("граница отверстия — часть границы области: номер должен быть > 0")
        if hole_point is None:
            hole_point = _polygon_centroid(pts)
        v, s, m = self._append(pts, mk, closed=True)
        return PlanarDomain(v, s, m, np.vstack([self.hole_points, [hole_point]]), self.regions)

    def with_interface(self, points: Array, *, closed: bool = False,
                       snap_tol: float = 1e-10) -> PlanarDomain:
        """Добавить внутреннюю границу раздела (ломаную), по которой пройдут рёбра.

        Её вершины должны лежать внутри области или на сторонах, а концы —
        совпадать с уже заданными вершинами или лежать на сегментах.

        Привязка: точка ломаной на расстоянии не более ``snap_tol``·L
        (L — размер области) от существующей вершины заменяется этой
        вершиной; иначе, если она так же близка к существующему сегменту,
        точка проецируется на сегмент и сегмент делится в ней на два
        с прежним номером. Так концы, вычисленные с ошибкой округления
        (например, через cos), попадают на стороны точно, и Triangle не
        создаёт лишних вершин и вырожденных треугольников рядом с ними.
        Рёбра нулевой длины и повторяющие существующий сегмент
        отбрасываются. ``snap_tol=0`` отключает привязку, кроме точного
        совпадения.
        """
        pts = np.array(points, dtype=np.float64).reshape(-1, 2)
        if pts.shape[0] < 2:
            raise MeshError("ломаная должна иметь не менее двух вершин")
        if not np.all(np.isfinite(pts)):
            raise MeshError("вершины ломаной содержат nan или inf")
        if snap_tol < 0:
            raise ValueError("snap_tol должен быть неотрицательным")
        allpts = np.vstack([self.vertices, pts])
        scale = max(float(np.ptp(allpts[:, 0])), float(np.ptp(allpts[:, 1])), 1e-300)
        tol = snap_tol * scale
        verts = [tuple(v) for v in self.vertices.tolist()]
        segs = [tuple(e) for e in self.segments.tolist()]
        marks = self.segment_markers.tolist()
        idx = [_insert_point(verts, segs, marks, p, tol) for p in pts]
        chain = list(pairwise(idx + idx[:1] if closed else idx))
        existing = {tuple(sorted(e)) for e in segs}
        for a, b in chain:
            key = tuple(sorted((a, b)))
            if a == b or key in existing:
                continue
            existing.add(key)
            segs.append((a, b))
            marks.append(0)
        return PlanarDomain(np.array(verts), np.array(segs, dtype=np.int64),
                            np.array(marks, dtype=np.int64), self.hole_points, self.regions)

    def with_region(self, x: float, y: float, label: int) -> PlanarDomain:
        """Пометить номером ``label`` подобласть, содержащую точку (x, y)."""
        return PlanarDomain(self.vertices, self.segments, self.segment_markers,
                            self.hole_points, np.vstack([self.regions, [[x, y, label]]]))


def _insert_point(verts: list[tuple[float, float]], segs: list[tuple[int, int]],
                  marks: list[int], p: Array, tol: float) -> int:
    """Номер вершины для точки p с привязкой к вершинам и сегментам (на месте)."""
    v = np.array(verts)
    d = np.hypot(v[:, 0] - p[0], v[:, 1] - p[1])
    k = int(np.argmin(d))
    if d[k] <= tol:
        return k
    if segs:
        s = np.array(segs)
        a, b = v[s[:, 0]], v[s[:, 1]]
        ab = b - a
        t = np.einsum("ij,ij->i", p - a, ab) / np.einsum("ij,ij->i", ab, ab)
        proj = a + np.clip(t, 0.0, 1.0)[:, None] * ab
        dist = np.hypot(proj[:, 0] - p[0], proj[:, 1] - p[1])
        inside = (t > 0.0) & (t < 1.0)
        dist[~inside] = np.inf
        j = int(np.argmin(dist))
        if dist[j] <= tol:
            new = len(verts)
            verts.append((float(proj[j, 0]), float(proj[j, 1])))
            i0, i1 = segs[j]
            segs[j] = (i0, new)
            segs.append((new, i1))
            marks.append(marks[j])
            return new
    verts.append((float(p[0]), float(p[1])))
    return len(verts) - 1


def _polygon_centroid(pts: Array) -> tuple[float, float]:
    origin = pts[0]
    loc = pts - origin
    x, y = loc[:, 0], loc[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    a = 0.5 * np.sum(cross)
    return (float(origin[0] + np.sum((x + np.roll(x, -1)) * cross) / (6 * a)),
            float(origin[1] + np.sum((y + np.roll(y, -1)) * cross) / (6 * a)))
