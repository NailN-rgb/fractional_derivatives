"""Генерация, проверка и сохранение двумерных сеток.

Пакет не зависит от прямого решателя и не меняет одномерный путь
(``core.grids.Grid1D``). Библиотека ``triangle`` импортируется только
при вызове ``triangulate``. Подключение сеток к 2D-операторам — отдельный этап.
"""

from .domain import PlanarDomain, circle_points, polygon_area
from .gmsh import read_msh, write_msh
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
from .refine import refine_uniform
from .unstructured import max_area_for_h, triangulate
from .vtk import write_vtu, write_vtu_series

__all__ = [
    "BOTTOM",
    "LEFT",
    "RIGHT",
    "TOP",
    "Mesh2D",
    "MeshError",
    "MeshQuality",
    "PlanarDomain",
    "RectGrid2D",
    "boundary_from_cells",
    "circle_points",
    "from_axes",
    "geometric_axis",
    "load",
    "load_mesh",
    "load_rect_grid",
    "max_area_for_h",
    "polygon_area",
    "read_msh",
    "rectangle",
    "refine_uniform",
    "save",
    "save_mesh",
    "save_rect_grid",
    "triangulate",
    "uniform_axis",
    "write_msh",
    "write_vtu",
    "write_vtu_series",
]
