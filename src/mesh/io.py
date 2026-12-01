"""Сохранение и загрузка сеток в формате .npz (только numpy).

Файл содержит поле ``format`` (тип объекта), ``version`` и массивы.
Метаданные хранятся строкой JSON. Загрузка выполняется с
``allow_pickle=False``, поэтому произвольные объекты Python не читаются.
Числа хранятся в двоичном виде, загрузка восстанавливает их побитово.

По умолчанию существующий файл не перезаписывается (``overwrite=False``).
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

import numpy as np

from .mesh2d import Mesh2D, MeshError
from .rect import RectGrid2D

FORMAT_VERSION = 1
MESH_FORMAT = "fracdiff-mesh2d"
RECT_FORMAT = "fracdiff-rectgrid2d"


def atomic_write(path: str | os.PathLike, suffix: str, write: Callable[[IO[bytes]], None],
                 overwrite: bool) -> Path:
    """Записать файл через временный файл и атомарную замену.

    Проверяет расширение и не перезаписывает существующий файл без
    ``overwrite=True``; при ошибке записи прежний файл остаётся целым.
    """
    path = Path(path)
    if path.suffix != suffix:
        raise ValueError(f"ожидается файл с расширением {suffix}: {path}")
    if path.exists() and not overwrite:
        raise FileExistsError(f"файл уже существует: {path} (overwrite=True для перезаписи)")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=suffix, dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            write(fh)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def _write_npz(path: str | os.PathLike, arrays: dict[str, Any], overwrite: bool) -> Path:
    return atomic_write(path, ".npz", lambda fh: np.savez(fh, **arrays), overwrite)


def _metadata_json(metadata: Any) -> np.ndarray:
    try:
        text = json.dumps(dict(metadata), ensure_ascii=False, sort_keys=True)
    except TypeError as exc:
        raise ValueError(f"метаданные должны сериализоваться в JSON: {exc}") from None
    return np.array(text)


def _header(kind: str) -> dict[str, np.ndarray]:
    return {"format": np.array(kind), "version": np.array(FORMAT_VERSION)}


def save_mesh(mesh: Mesh2D, path: str | os.PathLike, *, overwrite: bool = False) -> Path:
    return _write_npz(path, {
        **_header(MESH_FORMAT),
        "points": mesh.points,
        "cells": mesh.cells,
        "cell_type": np.array(mesh.cell_type),
        "subdomain": mesh.subdomain,
        "boundary_edges": mesh.boundary_edges,
        "boundary_marker": mesh.boundary_marker,
        "metadata": _metadata_json(mesh.metadata),
    }, overwrite)


def save_rect_grid(grid: RectGrid2D, path: str | os.PathLike, *,
                   overwrite: bool = False) -> Path:
    return _write_npz(path, {**_header(RECT_FORMAT), "x": grid.x, "y": grid.y}, overwrite)


def save(obj: Mesh2D | RectGrid2D, path: str | os.PathLike, *,
         overwrite: bool = False) -> Path:
    if isinstance(obj, Mesh2D):
        return save_mesh(obj, path, overwrite=overwrite)
    if isinstance(obj, RectGrid2D):
        return save_rect_grid(obj, path, overwrite=overwrite)
    raise TypeError(f"неподдерживаемый тип {type(obj).__name__}")


def _read(path: str | os.PathLike) -> tuple[str, dict[str, np.ndarray]]:
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    if "format" not in arrays or "version" not in arrays:
        raise MeshError(f"{path}: файл не является сохранённой сеткой")
    version = int(arrays["version"])
    if version > FORMAT_VERSION:
        raise MeshError(f"{path}: версия формата {version} новее поддерживаемой {FORMAT_VERSION}")
    return str(arrays["format"]), arrays


def load(path: str | os.PathLike, *, validate: bool = True) -> Mesh2D | RectGrid2D:
    """Загрузить сетку любого поддерживаемого типа.

    Для ``Mesh2D`` по умолчанию выполняется ``validate()``.
    """
    kind, a = _read(path)
    if kind == RECT_FORMAT:
        return RectGrid2D(x=a["x"], y=a["y"])
    if kind == MESH_FORMAT:
        mesh = Mesh2D(
            points=a["points"], cells=a["cells"], cell_type=str(a["cell_type"]),
            subdomain=a["subdomain"], boundary_edges=a["boundary_edges"],
            boundary_marker=a["boundary_marker"], metadata=json.loads(str(a["metadata"])),
        )
        return mesh.validate() if validate else mesh
    raise MeshError(f"{path}: неизвестный формат {kind!r}")


def load_mesh(path: str | os.PathLike, *, validate: bool = True) -> Mesh2D:
    obj = load(path, validate=validate)
    if not isinstance(obj, Mesh2D):
        raise MeshError(f"{path}: содержит {type(obj).__name__}, а не Mesh2D")
    return obj


def load_rect_grid(path: str | os.PathLike) -> RectGrid2D:
    obj = load(path)
    if not isinstance(obj, RectGrid2D):
        raise MeshError(f"{path}: содержит {type(obj).__name__}, а не RectGrid2D")
    return obj
