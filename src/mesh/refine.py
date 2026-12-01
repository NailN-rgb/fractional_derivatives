"""Равномерное измельчение сеток (вложенные последовательности для сходимости).

Треугольник делится средними линиями на 4 подобных треугольника
(«красное» измельчение): углы сетки сохраняются, диаметры уменьшаются ровно
вдвое. Четырёхугольник делится серединами рёбер и центром (средним
вершин, образом (0, 0) при билинейном отображении) на 4 четырёхугольника;
для прямоугольной сетки результат совпадает с ``RectGrid2D.refine``.

Новые узлы ставятся в середины прямолинейных рёбер: криволинейная граница
не уточняется (у многоугольной области граница точная).

Нумерация: старые узлы сохраняют номера; затем идут середины рёбер в порядке
``Mesh2D.edges()``; для четырёхугольников далее — центры ячеек. Дочерние
элементы ячейки e имеют номера 4e … 4e+3 и наследуют её подобласть;
граничное ребро делится на два с тем же номером сегмента и ориентацией.
"""

from __future__ import annotations

import numpy as np

from .mesh2d import IntArray, Mesh2D


def _edge_lookup(edges: IntArray, n_nodes: int, pairs: IntArray) -> IntArray:
    keys = edges[:, 0] * n_nodes + edges[:, 1]
    lo, hi = np.minimum(pairs[:, 0], pairs[:, 1]), np.maximum(pairs[:, 0], pairs[:, 1])
    q = lo * n_nodes + hi
    idx = np.searchsorted(keys, q)
    if np.any(idx >= keys.size) or np.any(keys[np.minimum(idx, keys.size - 1)] != q):
        raise ValueError("граничное ребро не является ребром элемента")
    return idx


def refine_uniform(mesh: Mesh2D, levels: int = 1) -> Mesh2D:
    """Измельчить все элементы ``levels`` раз."""
    if int(levels) != levels or levels < 0:
        raise ValueError("levels должен быть неотрицательным целым")
    for _ in range(int(levels)):
        mesh = _refine_once(mesh)
    return mesh


def _refine_once(mesh: Mesh2D) -> Mesh2D:
    n = mesh.n_nodes
    edges, cell_edges, _ = mesh.edges()            # edges упорядочены лексикографически
    mids = 0.5 * (mesh.points[edges[:, 0]] + mesh.points[edges[:, 1]])
    m = n + cell_edges                              # номера середин локальных рёбер
    v = mesh.cells
    if mesh.cell_type == "triangle":
        points = np.vstack([mesh.points, mids])
        children = np.stack([
            np.column_stack([v[:, 0], m[:, 0], m[:, 2]]),
            np.column_stack([m[:, 0], v[:, 1], m[:, 1]]),
            np.column_stack([m[:, 2], m[:, 1], v[:, 2]]),
            np.column_stack([m[:, 0], m[:, 1], m[:, 2]]),
        ], axis=1)
    else:
        centers = mesh.points[v].mean(axis=1)
        c = n + edges.shape[0] + np.arange(mesh.n_cells)
        points = np.vstack([mesh.points, mids, centers])
        children = np.stack([
            np.column_stack([v[:, 0], m[:, 0], c, m[:, 3]]),
            np.column_stack([m[:, 0], v[:, 1], m[:, 1], c]),
            np.column_stack([c, m[:, 1], v[:, 2], m[:, 2]]),
            np.column_stack([m[:, 3], c, m[:, 2], v[:, 3]]),
        ], axis=1)
    be = mesh.boundary_edges
    bm = n + _edge_lookup(edges, n, be)
    new_edges = np.stack([np.column_stack([be[:, 0], bm]),
                          np.column_stack([bm, be[:, 1]])], axis=1).reshape(-1, 2)
    meta = dict(mesh.metadata)
    meta["refinements"] = int(meta.get("refinements", 0)) + 1
    return Mesh2D(
        points=points,
        cells=children.reshape(-1, mesh.vertices_per_cell),
        cell_type=mesh.cell_type,
        subdomain=np.repeat(mesh.subdomain, 4),
        boundary_edges=new_edges,
        boundary_marker=np.repeat(mesh.boundary_marker, 2),
        metadata=meta,
    )
