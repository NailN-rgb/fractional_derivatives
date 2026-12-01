"""Неструктурированные треугольные сетки многоугольных областей.

Используется библиотека ``triangle`` — обёртка над программой Triangle
Дж. Шевчука (ограниченная триангуляция Делоне с контролем качества).
Это необязательная зависимость: ``uv sync --extra mesh`` или
``pip install triangle``. Остальной пакет ``src.mesh`` работает без неё.
Лицензия Triangle разрешает бесплатное некоммерческое использование.

Гарантии библиотеки: все входные сегменты представлены рёбрами сетки;
при ``min_angle`` ≤ ~33° алгоритм завершается, и все углы не меньше
заданного, кроме углов, уже меньших во входной геометрии;
площадь треугольников не превосходит ``max_area``.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

import numpy as np

from .domain import PlanarDomain
from .mesh2d import Mesh2D, MeshError, boundary_from_cells

MAX_MIN_ANGLE = 33.0


def _triangle() -> Any:
    try:
        return import_module("triangle")
    except ImportError:
        raise ImportError(
            "для неструктурированных сеток нужна библиотека triangle: "
            "uv sync --extra mesh (или pip install triangle)") from None


def max_area_for_h(h: float) -> float:
    """Площадь равностороннего треугольника со стороной h: √3/4·h²."""
    return float(np.sqrt(3.0) / 4.0 * h * h)


def triangulate(domain: PlanarDomain, *, max_area: float | None = None,
                h: float | None = None, min_angle: float = 30.0) -> Mesh2D:
    """Построить треугольную сетку области.

    ``max_area`` — наибольшая площадь треугольника; вместо неё можно задать
    характерный размер ``h`` (тогда max_area = √3/4·h²). ``min_angle`` —
    нижняя граница углов в градусах (0 — без контроля качества).

    Номера граничных сегментов переносятся на граничные рёбра; если заданы
    подобласти (``with_region``), их номера становятся ``subdomain``,
    иначе все элементы получают номер 1.
    """
    if max_area is not None and h is not None:
        raise ValueError("задайте либо max_area, либо h")
    if h is not None:
        if not h > 0:
            raise ValueError("h должен быть положительным")
        max_area = max_area_for_h(h)
    if max_area is not None and not max_area > 0:
        raise ValueError("max_area должна быть положительной")
    if not 0.0 <= min_angle <= MAX_MIN_ANGLE:
        raise ValueError(f"min_angle должен лежать в [0, {MAX_MIN_ANGLE}]: "
                         "при больших углах Triangle может не завершиться")
    tr = _triangle()

    flags = "p"
    if min_angle > 0:
        flags += f"q{min_angle:.12g}"
    if max_area is not None:
        flags += f"a{max_area:.17g}"
    data: dict[str, Any] = {
        # Библиотека требует записываемые массивы: передаём копии.
        "vertices": np.array(domain.vertices, dtype=np.float64),
        "segments": np.array(domain.segments, dtype=np.int32),
        "segment_markers": np.array(domain.segment_markers, dtype=np.int32).reshape(-1, 1),
    }
    if domain.hole_points.size:
        data["holes"] = np.array(domain.hole_points, dtype=np.float64)
    has_regions = domain.regions.size > 0
    if has_regions:
        flags += "A"
        regions = np.column_stack([domain.regions, np.zeros(domain.regions.shape[0])])
        data["regions"] = regions
    out = tr.triangulate(data, flags)
    if "triangles" not in out or out["triangles"].size == 0:
        raise MeshError("Triangle не построил ни одного треугольника "
                        "(проверьте отверстия и замкнутость границы)")

    points = np.asarray(out["vertices"], dtype=np.float64)
    cells = np.asarray(out["triangles"], dtype=np.int64)
    # Узлы, не вошедшие в треугольники (например, внутри отверстий), удаляем.
    used = np.unique(cells)
    if used.size != points.shape[0]:
        renum = np.full(points.shape[0], -1, dtype=np.int64)
        renum[used] = np.arange(used.size)
        points, cells = points[used], renum[cells]
        seg_out = renum[np.asarray(out["segments"], dtype=np.int64)]
    else:
        seg_out = np.asarray(out["segments"], dtype=np.int64)
    seg_marker = np.asarray(out["segment_markers"], dtype=np.int64).reshape(-1)

    if has_regions:
        sub = np.asarray(out["triangle_attributes"]).reshape(-1)
        if np.any(sub == 0):
            raise MeshError("часть треугольников не попала ни в одну подобласть: "
                            "добавьте метку with_region для каждой подобласти")
        sub = np.round(sub).astype(np.int64)
    else:
        sub = np.ones(cells.shape[0], dtype=np.int64)

    bedges = boundary_from_cells(cells)
    n = points.shape[0]
    valid = np.all(seg_out >= 0, axis=1)
    seg_out, seg_marker = seg_out[valid], seg_marker[valid]
    keys = np.sort(seg_out, axis=1) @ np.array([n, 1])
    order = np.argsort(keys)
    bkeys = np.sort(bedges, axis=1) @ np.array([n, 1])
    pos = np.searchsorted(keys[order], bkeys)
    pos = np.minimum(pos, keys.size - 1)
    found = keys[order][pos] == bkeys
    if not np.all(found):
        raise MeshError("граничное ребро сетки не лежит ни на одном заданном сегменте")
    bmarker = seg_marker[order][pos]
    if np.any(bmarker <= 0):
        raise MeshError("граничное ребро лежит на сегменте с номером 0 (внутренняя граница)")

    mesh = Mesh2D(points=points, cells=cells, cell_type="triangle", subdomain=sub,
                  boundary_edges=bedges, boundary_marker=bmarker,
                  metadata={"generator": "triangle", "flags": flags,
                            "max_area": max_area, "min_angle": min_angle,
                            "library_version": str(getattr(tr, "__version__", "unknown"))})
    return mesh.validate()
