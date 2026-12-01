"""Рисование двумерной сетки (требуется matplotlib, группа зависимостей viz)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..mesh.mesh2d import Mesh2D


def plot_mesh(mesh: Mesh2D, ax: Any = None, *, show_subdomains: bool = True,
              show_boundary: bool = True, node_labels: bool = False,
              cell_labels: bool = False, title: str | None = None) -> Any:
    """Нарисовать сетку: элементы (цвет — подобласть), граничные сегменты, номера.

    Возвращает объект осей matplotlib.
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PolyCollection

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    polys = mesh.points[mesh.cells]
    faces: Any = "none"
    if show_subdomains and np.unique(mesh.subdomain).size > 1:
        cmap = plt.get_cmap("Pastel1")
        labels = np.unique(mesh.subdomain)
        faces = [cmap(int(np.searchsorted(labels, s)) % cmap.N) for s in mesh.subdomain]
    ax.add_collection(PolyCollection(polys, facecolors=faces, edgecolors="0.35",
                                     linewidths=0.6))
    if show_boundary:
        cmap = plt.get_cmap("tab10")
        segments = mesh.points[mesh.boundary_edges]
        markers = np.unique(mesh.boundary_marker)
        for idx, mk in enumerate(markers):
            sel = mesh.boundary_marker == mk
            ax.add_collection(LineCollection(segments[sel], colors=[cmap(idx % 10)],
                                             linewidths=2.2, label=f"сегмент {mk}"))
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
    if node_labels:
        for k, (x, y) in enumerate(mesh.points):
            ax.annotate(str(k), (x, y), fontsize=7, color="tab:blue",
                        xytext=(2, 2), textcoords="offset points")
    if cell_labels:
        for e, (x, y) in enumerate(mesh.cell_centroids()):
            ax.text(x, y, str(e), fontsize=7, color="tab:red", ha="center", va="center")
    x0, x1, y0, y1 = mesh.bounding_box
    pad = 0.03 * max(x1 - x0, y1 - y0)
    ax.set_xlim(x0 - pad, x1 + pad)
    ax.set_ylim(y0 - pad, y1 + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title if title is not None else
                 f"{mesh.cell_type}: {mesh.n_nodes} узлов, {mesh.n_cells} элементов")
    return ax
