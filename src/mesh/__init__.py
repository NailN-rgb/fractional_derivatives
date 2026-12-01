"""Генерация, проверка и сохранение двумерных сеток.

Пакет не зависит от прямого решателя и не меняет одномерный путь
(``core.grids.Grid1D``). Подключение сеток к 2D-операторам — отдельный этап.
"""

from .io import load, load_mesh, load_rect_grid, save, save_mesh, save_rect_grid
from .mesh2d import Mesh2D, MeshError, MeshQuality, boundary_from_cells
from .rect import (
    BOTTOM,
    LEFT,
    RIGHT,
    TOP,
    RectGrid2D,
    from_axes,
    geometric_axis,
    rectangle,
    uniform_axis,
)

__all__ = [
    "BOTTOM", "LEFT", "RIGHT", "TOP",
    "Mesh2D", "MeshError", "MeshQuality", "RectGrid2D",
    "boundary_from_cells", "from_axes", "geometric_axis", "load", "load_mesh",
    "load_rect_grid", "rectangle", "save", "save_mesh", "save_rect_grid", "uniform_axis",
]
