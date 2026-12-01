"""Экспорт сеток и сеточных функций в формат VTK для ParaView.

Пишется XML-формат UnstructuredGrid (``.vtu``) в текстовом (ASCII) виде,
без сторонних зависимостей. Координата z равна 0. Числа с плавающей точкой
записываются с 17 значащими цифрами (``%.17g``), поэтому значения
восстанавливаются из файла без потерь.

Данные в файле:
* ``subdomain`` (CellData, Int64) — номер подобласти;
* при ``include_boundary=True`` граничные рёбра добавляются ячейками
  VTK_LINE, а ``boundary_marker`` (CellData) хранит номер сегмента
  (0 у двумерных ячеек; ``subdomain`` у рёбер равен 0);
* пользовательские ``point_data`` (по узлам: скаляры (N,) или векторы
  (N, 2)/(N, 3)) и ``cell_data`` (по элементам: (NT,) или (NT, 2)/(NT, 3)).
  Для рёбер границы пользовательские данные ячеек заполняются NaN.

``write_vtu_series`` пишет набор файлов по шагам времени и файл коллекции
``.pvd``, который ParaView открывает как анимацию.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import IO
from xml.sax.saxutils import quoteattr

import numpy as np

from ..types import Array
from .io import atomic_write
from .mesh2d import Mesh2D

VTK_LINE, VTK_TRIANGLE, VTK_QUAD = 3, 5, 9
_CELL_CODE = {"triangle": VTK_TRIANGLE, "quad": VTK_QUAD}


def _fmt(arr: Array, kind: str) -> str:
    arr = np.asarray(arr)
    spec = "%.17g" if kind == "f" else "%d"
    rows = arr.reshape(arr.shape[0], -1) if arr.ndim > 1 else arr.reshape(-1, 1)
    return "\n".join(" ".join(r) for r in np.char.mod(spec, rows))


def _data_array(name: str, values: Array) -> str:
    values = np.asarray(values)
    if np.issubdtype(values.dtype, np.integer):
        vtype, kind = "Int64", "i"
    else:
        vtype, kind = "Float64", "f"
        values = values.astype(np.float64)
    ncomp = 1 if values.ndim == 1 else values.shape[1]
    return (f'<DataArray type="{vtype}" Name={quoteattr(name)} '
            f'NumberOfComponents="{ncomp}" format="ascii">\n'
            f"{_fmt(values, kind)}\n</DataArray>\n")


def _as_field(name: str, values: Array, n: int, where: str) -> Array:
    arr = np.asarray(values)
    if arr.dtype == bool:
        arr = arr.astype(np.int64)
    if not (np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)):
        raise ValueError(f"{where} {name!r}: ожидаются числовые значения")
    if arr.ndim == 1 and arr.shape[0] == n:
        return arr
    if arr.ndim == 2 and arr.shape[0] == n and arr.shape[1] in (2, 3):
        if arr.shape[1] == 2:                      # 2D-вектор дополняется z=0
            arr = np.column_stack([arr, np.zeros(n, dtype=arr.dtype)])
        return arr
    raise ValueError(f"{where} {name!r}: ожидается форма ({n},), ({n}, 2) или ({n}, 3), "
                     f"получено {arr.shape}")


def vtu_text(mesh: Mesh2D, *, point_data: Mapping[str, Array] | None = None,
             cell_data: Mapping[str, Array] | None = None,
             include_boundary: bool = False) -> str:
    """Содержимое файла .vtu в виде строки."""
    point_data = dict(point_data or {})
    cell_data = dict(cell_data or {})
    reserved = {"subdomain", "boundary_marker"}
    clash = reserved & set(cell_data)
    if clash:
        raise ValueError(f"имена {sorted(clash)} зарезервированы")
    pfields = {k: _as_field(k, v, mesh.n_nodes, "point_data") for k, v in point_data.items()}
    cfields = {k: _as_field(k, v, mesh.n_cells, "cell_data") for k, v in cell_data.items()}

    cells = [mesh.cells]
    types = [np.full(mesh.n_cells, _CELL_CODE[mesh.cell_type])]
    sub = mesh.subdomain
    nb = mesh.boundary_edges.shape[0] if include_boundary else 0
    if include_boundary:
        cells.append(mesh.boundary_edges)
        types.append(np.full(nb, VTK_LINE))
        sub = np.concatenate([sub, np.zeros(nb, dtype=np.int64)])
        marker = np.concatenate([np.zeros(mesh.n_cells, dtype=np.int64), mesh.boundary_marker])
        for k, v in cfields.items():
            pad = np.full((nb,) + v.shape[1:], np.nan)
            cfields[k] = np.concatenate([v.astype(np.float64), pad])
    connectivity = np.concatenate([c.ravel() for c in cells])
    offsets = np.cumsum(np.concatenate([np.full(c.shape[0], c.shape[1]) for c in cells]))
    n_vtk_cells = mesh.n_cells + nb
    points3 = np.column_stack([mesh.points, np.zeros(mesh.n_nodes)])

    out = ['<?xml version="1.0"?>\n',
           ('<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian" '
            'header_type="UInt64">\n<UnstructuredGrid>\n'),
           f'<Piece NumberOfPoints="{mesh.n_nodes}" NumberOfCells="{n_vtk_cells}">\n',
           "<PointData>\n", *(_data_array(k, v) for k, v in pfields.items()), "</PointData>\n",
           "<CellData>\n", _data_array("subdomain", sub)]
    if include_boundary:
        out.append(_data_array("boundary_marker", marker))
    out += [*(_data_array(k, v) for k, v in cfields.items()), "</CellData>\n",
            "<Points>\n",
            (f'<DataArray type="Float64" NumberOfComponents="3" format="ascii">\n'
             f"{_fmt(points3, 'f')}\n</DataArray>\n</Points>\n"),
            "<Cells>\n",
            (f'<DataArray type="Int64" Name="connectivity" format="ascii">\n'
             f"{_fmt(connectivity, 'i')}\n</DataArray>\n"),
            (f'<DataArray type="Int64" Name="offsets" format="ascii">\n'
             f"{_fmt(offsets, 'i')}\n</DataArray>\n"),
            (f'<DataArray type="UInt8" Name="types" format="ascii">\n'
             f"{_fmt(np.concatenate(types), 'i')}\n</DataArray>\n"),
            "</Cells>\n</Piece>\n</UnstructuredGrid>\n</VTKFile>\n"]
    return "".join(out)


def _write_text(path: str | os.PathLike, suffix: str, text: str, overwrite: bool) -> Path:
    def write(fh: IO[bytes]) -> None:
        fh.write(text.encode("utf-8"))
    return atomic_write(path, suffix, write, overwrite)


def write_vtu(mesh: Mesh2D, path: str | os.PathLike, *,
              point_data: Mapping[str, Array] | None = None,
              cell_data: Mapping[str, Array] | None = None,
              include_boundary: bool = False, overwrite: bool = False) -> Path:
    """Записать сетку и данные в файл .vtu (по умолчанию без перезаписи)."""
    text = vtu_text(mesh, point_data=point_data, cell_data=cell_data,
                    include_boundary=include_boundary)
    return _write_text(path, ".vtu", text, overwrite)


def write_vtu_series(mesh: Mesh2D, directory: str | os.PathLike, times: Sequence[float],
                     point_data: Mapping[str, Array], *, basename: str = "solution",
                     include_boundary: bool = False, overwrite: bool = False) -> Path:
    """Записать временную серию: ``basename_0000.vtu``, … и ``basename.pvd``.

    ``point_data[name]`` — массив формы (число моментов, N) или
    (число моментов, N, 2|3). Возвращает путь к файлу .pvd.
    """
    times = np.asarray(times, dtype=np.float64).reshape(-1)
    if times.size == 0:
        raise ValueError("нужен хотя бы один момент времени")
    if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("моменты времени должны быть конечными и строго возрастать")
    if any(c in basename for c in "/\\") or not basename:
        raise ValueError("basename не должен содержать разделителей пути")
    fields = {k: np.asarray(v) for k, v in point_data.items()}
    for k, v in fields.items():
        if v.shape[0] != times.size:
            raise ValueError(f"point_data {k!r}: первая размерность {v.shape[0]} "
                             f"не равна числу моментов {times.size}")
    directory = Path(directory)
    pvd = directory / f"{basename}.pvd"
    names = [f"{basename}_{n:04d}.vtu" for n in range(times.size)]
    targets = [pvd] + [directory / nm for nm in names]
    if not overwrite:
        existing = [str(p) for p in targets if p.exists()]
        if existing:
            raise FileExistsError(f"файлы уже существуют: {existing[:3]} (overwrite=True)")
    # Сначала проверяем все кадры (формы данных), затем пишем.
    texts = [vtu_text(mesh, point_data={k: v[n] for k, v in fields.items()},
                      include_boundary=include_boundary) for n in range(times.size)]
    for nm, text in zip(names, texts):
        _write_text(directory / nm, ".vtu", text, overwrite)
    entries = "".join(f'<DataSet timestep="{t:.17g}" part="0" file={quoteattr(nm)}/>\n'
                      for t, nm in zip(times, names))
    collection = ('<?xml version="1.0"?>\n<VTKFile type="Collection" version="1.0" '
                  'byte_order="LittleEndian">\n<Collection>\n' + entries +
                  "</Collection>\n</VTKFile>\n")
    return _write_text(pvd, ".pvd", collection, overwrite)
