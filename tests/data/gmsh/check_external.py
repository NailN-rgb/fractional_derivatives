"""Проверка файлов проекта внешними программами (Gmsh, VTK, meshio).

Не входит в набор pytest: требует пакеты gmsh, vtk, meshio, не входящие
в зависимости проекта. Запуск из корня репозитория:
    uv run --with gmsh --with vtk --with meshio python tests/data/gmsh/check_external.py
Проверяется:
1. Gmsh открывает записанный MSH 2.2 (число узлов, элементов, физические
   группы) и пересохраняет его в MSH 4.1, который читает read_msh проекта.
2. VTK (vtkXMLUnstructuredGridReader — читатель ParaView) читает .vtu:
   координаты, типы ячеек, связность, данные в узлах и ячейках;
   vtkCellSizeFilter вычисляет площадь, сравнивается с Mesh2D.area().
3. meshio читает .vtu и .msh.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.mesh import read_msh, rectangle, write_msh, write_vtu


def meshes():
    g = rectangle(2.0, 1.0, 5, 3)
    sub = lambda x, y: np.where(x < 1.0, 1, 2)
    out = {"quad": g.to_mesh(subdomain=sub),
           "triangle": g.to_mesh("triangle", diagonal="crossed", subdomain=sub)}
    try:
        from src.mesh import PlanarDomain, circle_points, triangulate
        d = (PlanarDomain.rectangle(0, 2, 0, 1).with_hole(circle_points((0.5, 0.5), 0.2, 16), marker=5)
             .with_interface([[1, 0], [1, 1]]).with_region(0.1, 0.1, 1).with_region(1.5, 0.5, 2))
        out["unstructured"] = triangulate(d, h=0.1)
    except ImportError:
        pass
    return out


def check_gmsh(mesh, path):
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.open(str(path))
    n_nodes = len(gmsh.model.mesh.getNodes()[0])
    n2 = sum(len(t) for t in gmsh.model.mesh.getElements(2)[1])
    n1 = sum(len(t) for t in gmsh.model.mesh.getElements(1)[1])
    groups = sorted(gmsh.model.getPhysicalGroups())
    v41 = path.with_name(path.stem + "_v41.msh")
    gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
    gmsh.option.setNumber("Mesh.Binary", 0)
    gmsh.write(str(v41))
    gmsh.finalize()
    c = read_msh(v41)
    assert c.metadata["msh_version"] == "4.1"
    # Gmsh печатает 16 значащих цифр (не 17), поэтому координаты — с допуском.
    assert np.allclose(c.points, mesh.points, rtol=0, atol=1e-15)
    # Gmsh группирует элементы по сущностям: порядок элементов меняется,
    # поэтому сравниваются множества (элемент, подобласть) и (ребро, сегмент).
    def labelled(cells, labels):
        return sorted((tuple(row), int(lab)) for row, lab in zip(cells.tolist(), labels))
    assert labelled(c.cells, c.subdomain) == labelled(mesh.cells, mesh.subdomain)
    assert labelled(c.boundary_edges, c.boundary_marker) == \
        labelled(mesh.boundary_edges, mesh.boundary_marker)
    want = sorted([(1, int(t)) for t in np.unique(mesh.boundary_marker)] +
                  [(2, int(t)) for t in np.unique(mesh.subdomain)])
    assert n_nodes == mesh.n_nodes, (n_nodes, mesh.n_nodes)
    assert n2 == mesh.n_cells and n1 == mesh.boundary_edges.shape[0]
    assert groups == want, (groups, want)
    return (f"Gmsh {gmsh.__version__}: узлов {n_nodes}, элементов {n2}, рёбер {n1}, "
            f"групп {len(groups)}; пересохранённый им MSH 4.1 совпал с исходной сеткой")


def check_vtk(mesh, path, u):
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
    r = vtk.vtkXMLUnstructuredGridReader()
    r.SetFileName(str(path))
    r.Update()
    grid = r.GetOutput()
    pts = vtk_to_numpy(grid.GetPoints().GetData())
    assert np.array_equal(pts[:, :2], mesh.points) and np.all(pts[:, 2] == 0)
    code = {"triangle": vtk.VTK_TRIANGLE, "quad": vtk.VTK_QUAD}[mesh.cell_type]
    types = np.array([grid.GetCellType(i) for i in range(grid.GetNumberOfCells())])
    assert np.all(types == code)
    conn = np.array([[grid.GetCell(i).GetPointId(j) for j in range(mesh.vertices_per_cell)]
                     for i in range(grid.GetNumberOfCells())])
    assert np.array_equal(conn, mesh.cells)
    assert np.array_equal(vtk_to_numpy(grid.GetPointData().GetArray("u")), u)
    assert np.array_equal(vtk_to_numpy(grid.GetCellData().GetArray("subdomain")), mesh.subdomain)
    f = vtk.vtkCellSizeFilter()
    f.SetInputData(grid)
    f.Update()
    area = vtk_to_numpy(f.GetOutput().GetCellData().GetArray("Area"))
    assert np.allclose(area, mesh.cell_areas(), rtol=1e-12, atol=0)
    n_cells = grid.GetNumberOfCells()          # reader переиспользует объект вывода
    # Файл с граничными рёбрами (VTK_LINE) и номерами сегментов.
    wb = write_vtu(mesh, path.with_name(path.stem + "_b.vtu"), include_boundary=True)
    r.SetFileName(str(wb))
    r.Update()
    gb = r.GetOutput()
    tb = np.array([gb.GetCellType(i) for i in range(gb.GetNumberOfCells())])
    nb = mesh.boundary_edges.shape[0]
    assert np.sum(tb == vtk.VTK_LINE) == nb and np.sum(tb == code) == mesh.n_cells
    mk = vtk_to_numpy(gb.GetCellData().GetArray("boundary_marker"))
    assert np.array_equal(mk[mesh.n_cells:], mesh.boundary_marker)
    return (f"VTK {vtk.vtkVersion.GetVTKVersion()}: ячеек {n_cells}, "
            f"площадь {area.sum():.15g}; файл с границей: {nb} отрезков с номерами")


def check_meshio(mesh, vtu, msh):
    import meshio
    a = meshio.read(vtu)
    assert np.array_equal(a.points[:, :2], mesh.points)
    assert np.array_equal(a.cells[0].data, mesh.cells)
    b = meshio.read(msh)
    assert np.array_equal(b.points[:, :2], mesh.points)
    tri_or_quad = [blk for blk in b.cells if blk.type in ("triangle", "quad")]
    assert len(tri_or_quad) == 1 and np.array_equal(tri_or_quad[0].data, mesh.cells)
    lines = [blk for blk in b.cells if blk.type == "line"]
    assert np.array_equal(lines[0].data, mesh.boundary_edges)
    return f"meshio {meshio.__version__}: .vtu и .msh прочитаны, связность совпадает"


def main():
    with tempfile.TemporaryDirectory() as tmp:
        for name, mesh in meshes().items():
            x, y = mesh.coords
            u = np.sin(np.pi * x) * np.exp(y) / 3.0
            vtu = write_vtu(mesh, Path(tmp) / f"{name}.vtu", point_data={"u": u})
            msh = write_msh(mesh, Path(tmp) / f"{name}.msh")
            print(f"[{name}] {mesh.summary()}")
            for line in (check_gmsh(mesh, msh), check_vtk(mesh, vtu, u),
                         check_meshio(mesh, vtu, msh)):
                print("   ", line)
    print("Все внешние проверки пройдены.")


if __name__ == "__main__":
    main()
