"""Обмен сетками с Gmsh в текстовом формате MSH (без сторонних зависимостей).

Запись: MSH 2.2 ASCII — формат читают Gmsh 2–4, meshio и большинство
программ МКЭ. Граничные рёбра пишутся линейными элементами (тип 1)
с физическим тегом, равным номеру сегмента; элементы — треугольниками
(тип 2) или четырёхугольниками (тип 3) с физическим тегом, равным номеру
подобласти. Второй (элементарный) тег совпадает с физическим.

Чтение: MSH 2.2 и 4.1 ASCII, линейные элементы (точки, отрезки,
треугольники, четырёхугольники). Правила преобразования в ``Mesh2D``:
* координата z должна быть нулевой (плоская сетка в плоскости xy);
* номер подобласти — физический тег элемента; если в файле нет физических
  групп, используется элементарный тег (номер поверхности);
* элементы, заданные по часовой стрелке, переупорядочиваются;
* граничные рёбра и их ориентация (область слева) определяются по
  элементам, номер сегмента берётся у совпадающего линейного элемента;
  рёбра упорядочены как линейные элементы в файле;
  граничное ребро без линейного элемента — ошибка, если не задан
  ``unmarked_boundary``;
* линейные элементы внутри области (границы раздела) в сетку не входят,
  их число по тегам сохраняется в metadata["interface_lines"];
* узлы, не входящие в элементы, отбрасываются;
* имена физических групп сохраняются в metadata["physical_names"].
Двоичные файлы, элементы высокого порядка, смешанные треугольники и
четырёхугольники и трёхмерные сетки не поддерживаются.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import IO, Any

import numpy as np

from .io import atomic_write
from .mesh2d import IntArray, Mesh2D, MeshError, boundary_from_cells

GMSH_LINE, GMSH_TRIANGLE, GMSH_QUAD, GMSH_POINT = 1, 2, 3, 15
_NODES_PER_TYPE = {GMSH_LINE: 2, GMSH_TRIANGLE: 3, GMSH_QUAD: 4, GMSH_POINT: 1}
_TYPE_OF_CELL = {"triangle": GMSH_TRIANGLE, "quad": GMSH_QUAD}


# --- запись -----------------------------------------------------------------

def msh_text(mesh: Mesh2D) -> str:
    names = _physical_names_for(mesh)
    lines = ["$MeshFormat", "2.2 0 8", "$EndMeshFormat"]
    if names:
        lines += ["$PhysicalNames", str(len(names))]
        lines += [f'{dim} {tag} "{name}"' for dim, tag, name in names]
        lines.append("$EndPhysicalNames")
    lines += ["$Nodes", str(mesh.n_nodes)]
    ids = np.arange(1, mesh.n_nodes + 1)
    xyz = np.char.mod("%.17g", np.column_stack([mesh.points, np.zeros(mesh.n_nodes)]))
    lines += [f"{i} {' '.join(r)}" for i, r in zip(ids, xyz)]
    lines += ["$EndNodes", "$Elements", str(mesh.boundary_edges.shape[0] + mesh.n_cells)]
    eid = 1
    for (a, b), mk in zip(mesh.boundary_edges + 1, mesh.boundary_marker):
        lines.append(f"{eid} {GMSH_LINE} 2 {mk} {mk} {a} {b}")
        eid += 1
    code = _TYPE_OF_CELL[mesh.cell_type]
    for cell, sd in zip(mesh.cells + 1, mesh.subdomain):
        lines.append(f"{eid} {code} 2 {sd} {sd} {' '.join(map(str, cell))}")
        eid += 1
    lines.append("$EndElements")
    return "\n".join(lines) + "\n"


def _physical_names_for(mesh: Mesh2D) -> list[tuple[int, int, str]]:
    stored: dict[str, dict[str, str]] = mesh.metadata.get("physical_names", {}) or {}
    out = []
    for dim, tags, prefix in ((1, np.unique(mesh.boundary_marker), "boundary"),
                              (2, np.unique(mesh.subdomain), "subdomain")):
        for tag in tags:
            if tag <= 0:
                continue
            name = stored.get(str(dim), {}).get(str(tag), f"{prefix}_{tag}")
            out.append((dim, int(tag), name.replace('"', "'")))
    return out


def write_msh(mesh: Mesh2D, path: str | os.PathLike, *, overwrite: bool = False) -> Path:
    """Записать сетку в файл Gmsh MSH 2.2 ASCII (по умолчанию без перезаписи)."""
    text = msh_text(mesh)

    def write(fh: IO[bytes]) -> None:
        fh.write(text.encode("utf-8"))
    return atomic_write(path, ".msh", write, overwrite)


# --- чтение -----------------------------------------------------------------

def _sections(text: str) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {}
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("$") and not line.startswith("$End"):
            name = line[1:]
            end = f"$End{name}"
            j = i + 1
            while j < len(lines) and lines[j].strip() != end:
                j += 1
            if j == len(lines):
                raise MeshError(f"раздел ${name} не закрыт")
            sections.setdefault(name, lines[i + 1:j])
            i = j
        i += 1
    return sections


def _tokens(lines: list[str]) -> Iterator[str]:
    for line in lines:
        yield from line.split()


class _Elements:
    """Собранные элементы: тип, физический и элементарный теги, узлы."""

    def __init__(self) -> None:
        self.by_type: dict[int, list[tuple[int, int, list[int]]]] = {}

    def add(self, etype: int, phys: int, elem: int, nodes: list[int]) -> None:
        if etype not in _NODES_PER_TYPE:
            raise MeshError(f"тип элемента Gmsh {etype} не поддерживается "
                            "(только линейные: 1, 2, 3, 15)")
        self.by_type.setdefault(etype, []).append((phys, elem, nodes))


def _read_v2(sec: dict[str, list[str]]) -> tuple[dict[int, Array3], _Elements]:
    tok = _tokens(sec["Nodes"])
    n = int(next(tok))
    nodes = {}
    for _ in range(n):
        tag = int(next(tok))
        nodes[tag] = (float(next(tok)), float(next(tok)), float(next(tok)))
    elems = _Elements()
    tok = _tokens(sec["Elements"])
    for _ in range(int(next(tok))):
        next(tok)                                   # номер элемента
        etype, ntags = int(next(tok)), int(next(tok))
        tags = [int(next(tok)) for _ in range(ntags)]
        if etype not in _NODES_PER_TYPE:
            raise MeshError(f"тип элемента Gmsh {etype} не поддерживается "
                            "(только линейные: 1, 2, 3, 15)")
        conn = [int(next(tok)) for _ in range(_NODES_PER_TYPE[etype])]
        elems.add(etype, tags[0] if ntags > 0 else 0, tags[1] if ntags > 1 else 0, conn)
    return nodes, elems


def _read_v4(sec: dict[str, list[str]]) -> tuple[dict[int, Array3], _Elements]:
    phys_of: dict[tuple[int, int], int] = {}
    if "Entities" in sec:
        tok = _tokens(sec["Entities"])
        counts = [int(next(tok)) for _ in range(4)]
        for dim, cnt in enumerate(counts):
            for _ in range(cnt):
                tag = int(next(tok))
                for _ in range(3 if dim == 0 else 6):
                    next(tok)                       # координаты / габариты
                nphys = int(next(tok))
                phys = [int(next(tok)) for _ in range(nphys)]
                phys_of[(dim, tag)] = phys[0] if phys else 0
                if dim > 0:
                    for _ in range(int(next(tok))):
                        next(tok)                   # ограничивающие сущности
    tok = _tokens(sec["Nodes"])
    nblocks, _, _, _ = (int(next(tok)) for _ in range(4))
    nodes = {}
    for _ in range(nblocks):
        _, _, parametric, count = (int(next(tok)) for _ in range(4))
        tags = [int(next(tok)) for _ in range(count)]
        ncoord = 3
        if parametric:
            raise MeshError("параметрические координаты узлов не поддерживаются")
        for tag in tags:
            nodes[tag] = tuple(float(next(tok)) for _ in range(ncoord))
    elems = _Elements()
    tok = _tokens(sec["Elements"])
    nblocks, _, _, _ = (int(next(tok)) for _ in range(4))
    for _ in range(nblocks):
        dim, etag, etype, count = (int(next(tok)) for _ in range(4))
        if etype not in _NODES_PER_TYPE:
            raise MeshError(f"тип элемента Gmsh {etype} не поддерживается "
                            "(только линейные: 1, 2, 3, 15)")
        k = _NODES_PER_TYPE[etype]
        phys = phys_of.get((dim, etag), 0)
        for _ in range(count):
            next(tok)
            elems.add(etype, phys, etag, [int(next(tok)) for _ in range(k)])
    return nodes, elems


Array3 = tuple[float, float, float]


def _physical_names(sec: dict[str, list[str]]) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    lines = sec.get("PhysicalNames", [])
    for line in lines[1:]:
        parts = line.strip().split(maxsplit=2)
        if len(parts) == 3:
            out.setdefault(parts[0], {})[parts[1]] = parts[2].strip().strip('"')
    return out


def _undirected_keys(edges: IntArray, n: int) -> IntArray:
    e = np.sort(edges, axis=1)
    return e[:, 0] * n + e[:, 1]


def read_msh(path: str | os.PathLike, *, unmarked_boundary: int | None = None,
             z_tol: float = 1e-12) -> Mesh2D:
    """Прочитать плоскую сетку из файла Gmsh MSH 2.2 или 4.1 (ASCII)."""
    path = Path(path)
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise MeshError(f"{path}: двоичные файлы MSH не поддерживаются") from None
    sec = _sections(text)
    if "MeshFormat" not in sec or not sec["MeshFormat"]:
        raise MeshError(f"{path}: нет раздела $MeshFormat")
    fmt = sec["MeshFormat"][0].split()
    version, filetype = fmt[0], int(fmt[1])
    if filetype != 0:
        raise MeshError(f"{path}: двоичные файлы MSH не поддерживаются")
    for need in ("Nodes", "Elements"):
        if need not in sec:
            raise MeshError(f"{path}: нет раздела ${need}")
    try:
        if version.startswith("2."):
            nodes, elems = _read_v2(sec)
        elif version.startswith("4."):
            nodes, elems = _read_v4(sec)
        else:
            raise MeshError(f"{path}: версия MSH {version} не поддерживается (2.2, 4.1)")
    except (StopIteration, ValueError) as exc:
        if isinstance(exc, MeshError):
            raise
        raise MeshError(f"{path}: файл повреждён или усечён ({exc})") from None

    cell_types = [t for t in (GMSH_TRIANGLE, GMSH_QUAD) if t in elems.by_type]
    if not cell_types:
        raise MeshError(f"{path}: нет двумерных элементов (треугольников или четырёхугольников)")
    if len(cell_types) > 1:
        raise MeshError(f"{path}: смешанные треугольники и четырёхугольники не поддерживаются")
    ctype = cell_types[0]
    recs = elems.by_type[ctype]
    has_phys = any(p != 0 for _, recs_t in elems.by_type.items() for p, _, _ in recs_t)

    tags = np.array(sorted({n for _, _, c in recs for n in c}), dtype=np.int64)
    missing = [t for t in tags.tolist() if t not in nodes]
    if missing:
        raise MeshError(f"{path}: элементы ссылаются на отсутствующие узлы {missing[:5]}")
    xyz = np.array([nodes[t] for t in tags.tolist()], dtype=np.float64)
    scale = max(float(np.ptp(xyz[:, 0])), float(np.ptp(xyz[:, 1])), 1.0)
    if np.any(np.abs(xyz[:, 2]) > z_tol * scale):
        raise MeshError(f"{path}: сетка не лежит в плоскости z=0")
    index = {t: i for i, t in enumerate(tags.tolist())}

    cells = np.array([[index[n] for n in c] for _, _, c in recs], dtype=np.int64)
    sub = np.array([p if has_phys else e for p, e, _ in recs], dtype=np.int64)
    pts = xyz[:, :2]
    tmp = Mesh2D(points=pts, cells=cells, cell_type="triangle" if ctype == GMSH_TRIANGLE else "quad",
                 subdomain=sub, boundary_edges=np.zeros((0, 2), dtype=np.int64),
                 boundary_marker=np.zeros(0, dtype=np.int64))
    cw = tmp.signed_cell_areas() < 0
    cells[cw] = cells[cw, ::-1]

    bedges = boundary_from_cells(cells)
    n = pts.shape[0]
    line_keys: dict[int, tuple[int, int]] = {}            # ключ ребра → (порядок, тег)
    interface: dict[str, int] = {}
    bkeys = _undirected_keys(bedges, n)
    bset = set(bkeys.tolist())
    for pos, (p, e, c) in enumerate(elems.by_type.get(GMSH_LINE, [])):
        if c[0] not in index or c[1] not in index:
            continue
        key = int(_undirected_keys(np.array([[index[c[0]], index[c[1]]]]), n)[0])
        tag = p if has_phys else e
        if key in bset:
            line_keys.setdefault(key, (pos, tag))
        else:
            interface[str(tag)] = interface.get(str(tag), 0) + 1
    # Порядок граничных рёбер — порядок линейных элементов в файле
    # (неотмеченные рёбра — в конце): запись и чтение не меняют сетку.
    big = len(bkeys) + len(elems.by_type.get(GMSH_LINE, []))
    order = np.argsort([line_keys.get(int(k), (big, 0))[0] for k in bkeys], kind="stable")
    bedges, bkeys = bedges[order], bkeys[order]
    markers = np.array([line_keys.get(int(k), (0, -1))[1] for k in bkeys], dtype=np.int64)
    unmarked = int(np.sum(markers < 0))
    if unmarked:
        if unmarked_boundary is None:
            raise MeshError(f"{path}: {unmarked} граничных рёбер без линейных элементов "
                            "(задайте unmarked_boundary=номер)")
        markers[markers < 0] = unmarked_boundary

    meta: dict[str, Any] = {"generator": "gmsh-file", "msh_version": version,
                            "source": path.name, "physical_names": _physical_names(sec),
                            "tags": "physical" if has_phys else "elementary"}
    if interface:
        meta["interface_lines"] = interface
    if unmarked:
        meta["unmarked_boundary_edges"] = unmarked
    return Mesh2D(points=pts, cells=cells, cell_type=tmp.cell_type, subdomain=sub,
                  boundary_edges=bedges, boundary_marker=markers, metadata=meta).validate()
