"""Генерация эталонных файлов Gmsh для tests/test_mesh2d_export.py.

Требует пакет gmsh (в зависимости проекта не входит):
    uv run --with gmsh python tests/data/gmsh/make_fixtures.py
Файлы создаются рядом со скриптом; ожидаемые величины, вычисленные
через API Gmsh (независимо от читателя проекта), пишутся в expected.json.
"""

import json
from pathlib import Path

import gmsh
import numpy as np

HERE = Path(__file__).resolve().parent


def physical_lengths_and_area():
    """Длины физических линий и площади физических поверхностей по данным Gmsh."""
    lengths, areas = {}, {}
    for dim, tag in gmsh.model.getPhysicalGroups():
        total = 0.0
        for ent in gmsh.model.getEntitiesForPhysicalGroup(dim, tag):
            types, _, nodes = gmsh.model.mesh.getElements(dim, ent)
            for t, conn in zip(types, nodes):
                _, _, _, nv, _, _ = gmsh.model.mesh.getElementProperties(t)
                conn = np.asarray(conn, dtype=np.int64).reshape(-1, nv)
                xyz = np.array([gmsh.model.mesh.getNode(int(n))[0][:2] for n in conn.ravel()])
                xyz = xyz.reshape(conn.shape[0], nv, 2)
                if dim == 1:
                    total += np.sum(np.linalg.norm(xyz[:, 1] - xyz[:, 0], axis=1))
                else:
                    x, y = xyz[..., 0], xyz[..., 1]
                    total += np.sum(np.abs(0.5 * np.sum(x * np.roll(y, -1, 1) - np.roll(x, -1, 1) * y, 1)))
        (lengths if dim == 1 else areas)[str(tag)] = float(total)
    return lengths, areas


def counts():
    n_nodes = len(gmsh.model.mesh.getNodes()[0])
    n_cells = sum(len(t) for t in gmsh.model.mesh.getElements(2)[1])
    return n_nodes, n_cells


def save(name, expected):
    lengths, areas = physical_lengths_and_area()
    n_nodes, n_cells = counts()
    expected[name] = {"lengths": lengths, "areas": areas, "n_cells": n_cells,
                      "n_nodes_total": n_nodes}
    for version in (2.2, 4.1):
        gmsh.option.setNumber("Mesh.MshFileVersion", version)
        gmsh.option.setNumber("Mesh.Binary", 0)
        gmsh.write(str(HERE / f"{name}_v{str(version).replace('.', '')}.msh"))


def plate_with_hole():
    """[0,2]×[0,1] с отверстием радиуса 0.25 в (0.5, 0.5), треугольники."""
    gmsh.model.add("plate_with_hole")
    occ = gmsh.model.occ
    rect = occ.addRectangle(0, 0, 0, 2, 1)
    disk = occ.addDisk(0.5, 0.5, 0, 0.25, 0.25)
    occ.cut([(2, rect)], [(2, disk)])
    occ.synchronize()
    bottom, right, top, left, hole = [], [], [], [], []
    for _, c in gmsh.model.getEntities(1):
        x0, y0, _, x1, y1, _ = gmsh.model.getBoundingBox(1, c)
        if abs(y0) < 1e-5 and abs(y1) < 1e-5:
            bottom.append(c)
        elif abs(x0 - 2) < 1e-5 and abs(x1 - 2) < 1e-5:
            right.append(c)
        elif abs(y0 - 1) < 1e-5 and abs(y1 - 1) < 1e-5:
            top.append(c)
        elif abs(x0) < 1e-5 and abs(x1) < 1e-5:
            left.append(c)
        else:
            hole.append(c)
    for tag, curves in ((1, bottom), (2, right), (3, top), (4, left), (5, hole)):
        gmsh.model.addPhysicalGroup(1, curves, tag, name=f"side{tag}")
    surf = [s for _, s in gmsh.model.getEntities(2)]
    gmsh.model.addPhysicalGroup(2, surf, 7, name="plate")
    gmsh.option.setNumber("Mesh.MeshSizeMax", 0.25)
    gmsh.model.mesh.generate(2)


def two_blocks_quads():
    """[0,2]×[0,1] из двух квадратов, структурированные четырёхугольники.

    Подобласти 11 (x<1) и 12 (x>1); граница раздела x=1 — физическая линия 9.
    """
    gmsh.model.add("two_blocks")
    geo = gmsh.model.geo
    p = [geo.addPoint(x, y, 0) for x, y in ((0, 0), (1, 0), (2, 0), (2, 1), (1, 1), (0, 1))]
    l_b1, l_b2 = geo.addLine(p[0], p[1]), geo.addLine(p[1], p[2])
    l_r = geo.addLine(p[2], p[3])
    l_t2, l_t1 = geo.addLine(p[3], p[4]), geo.addLine(p[4], p[5])
    l_l = geo.addLine(p[5], p[0])
    l_m = geo.addLine(p[1], p[4])
    s1 = geo.addPlaneSurface([geo.addCurveLoop([l_b1, l_m, l_t1, l_l])])
    s2 = geo.addPlaneSurface([geo.addCurveLoop([l_b2, l_r, l_t2, -l_m])])
    geo.synchronize()
    for c in (l_b1, l_b2, l_r, l_t2, l_t1, l_l, l_m):
        gmsh.model.mesh.setTransfiniteCurve(c, 5)
    for s in (s1, s2):
        gmsh.model.mesh.setTransfiniteSurface(s)
        gmsh.model.mesh.setRecombine(2, s)
    for tag, curves in ((1, [l_b1, l_b2]), (2, [l_r]), (3, [l_t2, l_t1]), (4, [l_l]), (9, [l_m])):
        gmsh.model.addPhysicalGroup(1, curves, tag)
    gmsh.model.addPhysicalGroup(2, [s1], 11)
    gmsh.model.addPhysicalGroup(2, [s2], 12)
    gmsh.model.mesh.generate(2)


def main():
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    expected = {"gmsh_version": gmsh.__version__}
    for build, name in ((plate_with_hole, "plate_with_hole"), (two_blocks_quads, "two_blocks_quads")):
        build()
        save(name, expected)
        gmsh.model.remove()
    gmsh.finalize()
    (HERE / "expected.json").write_text(json.dumps(expected, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
