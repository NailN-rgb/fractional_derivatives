"""Экспорт в VTK (.vtu/.pvd) и обмен с Gmsh (MSH 2.2/4.1).

Независимые эталоны: файлы tests/data/gmsh/*.msh созданы программой
Gmsh 4.15.2 (скрипт make_fixtures.py), ожидаемые длины физических линий,
площади подобластей и число элементов посчитаны через API Gmsh и хранятся
в expected.json. Критерии: совпадение числа элементов, длин и площадей
с допуском 1e-12; одинаковый результат для версий 2.2 и 4.1; побитовое
совпадение координат после записи и повторного чтения MSH и VTU.
"""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from src.mesh import (Mesh2D, MeshError, PlanarDomain, read_msh, rectangle, refine_uniform,
                      write_msh, write_vtu, write_vtu_series)
from src.mesh.gmsh import msh_text

DATA = Path(__file__).parent / "data" / "gmsh"
EXPECTED = json.loads((DATA / "expected.json").read_text())
FIXTURES = [(name, v) for name in ("plate_with_hole", "two_blocks_quads") for v in ("22", "41")]


def sample_meshes():
    g = rectangle(2.0, 1.0, 4, 3)
    sub = lambda x, y: np.where(x < 1.0, 1, 2)
    return {"quad": g.to_mesh(subdomain=sub),
            "triangle": g.to_mesh("triangle", diagonal="alternate", subdomain=sub)}


# --- чтение файлов настоящего Gmsh ------------------------------------------

@pytest.mark.parametrize("name,version", FIXTURES)
def test_read_gmsh_fixtures(name, version):
    m = read_msh(DATA / f"{name}_v{version}.msh")
    exp = EXPECTED[name]
    assert m.check() == []
    assert m.n_cells == exp["n_cells"]
    assert np.all(m.signed_cell_areas() > 0)
    for tag, area in exp["areas"].items():
        assert m.cell_areas()[m.subdomain == int(tag)].sum() == pytest.approx(area, rel=1e-12)
    assert set(np.unique(m.subdomain).tolist()) == {int(t) for t in exp["areas"]}
    boundary_tags = set(np.unique(m.boundary_marker).tolist())
    for tag, length in exp["lengths"].items():
        if int(tag) in boundary_tags:
            assert m.boundary_length(int(tag)) == pytest.approx(length, rel=1e-12)
    assert m.metadata["msh_version"].startswith(version[0])


def test_versions_22_and_41_agree():
    for name in ("plate_with_hole", "two_blocks_quads"):
        a, b = (read_msh(DATA / f"{name}_v{v}.msh") for v in ("22", "41"))
        np.testing.assert_array_equal(a.points, b.points)
        np.testing.assert_array_equal(a.cells, b.cells)
        np.testing.assert_array_equal(a.boundary_marker, b.boundary_marker)


def test_fixture_specific_properties():
    plate = read_msh(DATA / "plate_with_hole_v41.msh")
    assert plate.euler_characteristic() == 0                 # одно отверстие
    assert plate.metadata["physical_names"]["2"] == {"7": "plate"}
    assert plate.metadata["physical_names"]["1"]["5"] == "side5"
    blocks = read_msh(DATA / "two_blocks_quads_v22.msh")
    assert blocks.cell_type == "quad" and blocks.euler_characteristic() == 1
    assert blocks.metadata["interface_lines"] == {"9": 4}   # граница раздела x=1
    assert 9 not in blocks.boundary_marker
    q = blocks.quality()
    assert q.min_angle == pytest.approx(90.0) and q.max_angle == pytest.approx(90.0)


# --- запись и повторное чтение MSH ------------------------------------------

@pytest.mark.parametrize("kind", ["quad", "triangle"])
def test_msh_roundtrip(kind, tmp_path):
    m = sample_meshes()[kind]
    r = read_msh(write_msh(m, tmp_path / "m.msh"))
    np.testing.assert_array_equal(r.points, m.points)        # %.17g — без потерь
    np.testing.assert_array_equal(r.cells, m.cells)
    np.testing.assert_array_equal(r.subdomain, m.subdomain)
    np.testing.assert_array_equal(r.boundary_edges, m.boundary_edges)
    np.testing.assert_array_equal(r.boundary_marker, m.boundary_marker)
    assert r.metadata["physical_names"]["1"]["2"] == "boundary_2"
    assert r.metadata["physical_names"]["2"]["1"] == "subdomain_1"


def test_msh_roundtrip_of_gmsh_fixture_keeps_names(tmp_path):
    m = read_msh(DATA / "plate_with_hole_v22.msh")
    r = read_msh(write_msh(m, tmp_path / "p.msh"))
    np.testing.assert_array_equal(r.points, m.points)
    assert r.metadata["physical_names"] == m.metadata["physical_names"]


def test_msh_roundtrip_unstructured(tmp_path):
    pytest.importorskip("triangle")
    from src.mesh import circle_points, triangulate
    d = (PlanarDomain.rectangle(0, 2, 0, 1).with_hole(circle_points((0.5, 0.5), 0.2, 12), marker=5)
         .with_interface([[1, 0], [1, 1]]).with_region(0.1, 0.1, 1).with_region(1.5, 0.5, 2))
    m = triangulate(d, h=0.15)
    r = read_msh(write_msh(m, tmp_path / "u.msh"))
    np.testing.assert_array_equal(r.cells, m.cells)
    np.testing.assert_array_equal(r.boundary_marker, m.boundary_marker)


def test_msh_text_layout():
    m = rectangle(1.0, 1.0, 1, 1).to_mesh()
    text = msh_text(m)
    assert text.startswith("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n")
    assert "1 1 2 1 1 1 2" in text                           # нижнее ребро, сегмент 1
    assert "5 3 2 1 1 1 2 4 3" in text                       # четырёхугольник, нумерация с 1


# --- ошибки чтения ------------------------------------------------------------

def _write(tmp_path, body, name="bad.msh"):
    p = tmp_path / name
    p.write_text(body)
    return p


TRI_V22 = """$MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
3
1 0 0 {z}
2 1 0 0
3 0 1 0
$EndNodes
$Elements
{n}
1 2 2 1 1 1 {b} {c}
{lines}$EndElements
"""


def test_read_reorients_clockwise_cells(tmp_path):
    lines = "2 1 2 4 4 1 2\n3 1 2 4 4 2 3\n4 1 2 4 4 3 1\n"
    p = _write(tmp_path, TRI_V22.format(z=0, n=4, b=3, c=2, lines=lines))
    m = read_msh(p)
    assert m.signed_cell_areas()[0] > 0
    assert m.boundary_marker.tolist() == [4, 4, 4]


def test_read_errors(tmp_path):
    no_lines = TRI_V22.format(z=0, n=1, b=2, c=3, lines="")
    with pytest.raises(MeshError, match="без линейных"):
        read_msh(_write(tmp_path, no_lines))
    m = read_msh(_write(tmp_path, no_lines, "ok.msh"), unmarked_boundary=1)
    assert m.boundary_marker.tolist() == [1, 1, 1] and m.metadata["unmarked_boundary_edges"] == 3
    with pytest.raises(MeshError, match="z=0"):
        read_msh(_write(tmp_path, TRI_V22.format(z=0.5, n=1, b=2, c=3, lines=""), "z.msh"),
                 unmarked_boundary=1)
    with pytest.raises(MeshError, match="двоичные"):
        read_msh(_write(tmp_path, "$MeshFormat\n4.1 1 8\n$EndMeshFormat\n", "bin.msh"))
    with pytest.raises(MeshError, match="версия"):
        read_msh(_write(tmp_path, "$MeshFormat\n3.0 0 8\n$EndMeshFormat\n$Nodes\n$EndNodes\n"
                        "$Elements\n$EndElements\n", "v3.msh"))
    with pytest.raises(MeshError, match="не закрыт"):
        read_msh(_write(tmp_path, "$MeshFormat\n2.2 0 8\n", "open.msh"))
    second_order = TRI_V22.replace("1 2 2 1 1 1 {b} {c}", "1 9 2 1 1 1 2 3 1 2 3").format(
        z=0, n=1, b=0, c=0, lines="")
    with pytest.raises(MeshError, match="не поддерживается"):
        read_msh(_write(tmp_path, second_order, "p2.msh"))
    truncated = TRI_V22.format(z=0, n=5, b=2, c=3, lines="")
    with pytest.raises(MeshError, match="повреждён"):
        read_msh(_write(tmp_path, truncated, "trunc.msh"))


def test_write_msh_protects_existing(tmp_path):
    m = sample_meshes()["quad"]
    p = write_msh(m, tmp_path / "m.msh")
    with pytest.raises(FileExistsError):
        write_msh(m, p)
    with pytest.raises(ValueError):
        write_msh(m, tmp_path / "m.txt")
    write_msh(m, p, overwrite=True)


# --- VTK ----------------------------------------------------------------------

def parse_vtu(path):
    """Независимый разбор .vtu средствами xml.etree: массивы по именам."""
    root = ET.parse(path).getroot()
    piece = root.find("./UnstructuredGrid/Piece")
    def arrays(tag):
        out = {}
        for da in piece.find(tag).findall("DataArray"):
            dtype = np.float64 if da.get("type") == "Float64" else np.int64
            vals = np.array(da.text.split(), dtype=dtype)
            nc = int(da.get("NumberOfComponents", "1"))
            out[da.get("Name")] = vals.reshape(-1, nc) if nc > 1 else vals
        return out
    pts = np.array(piece.find("Points/DataArray").text.split(), dtype=np.float64).reshape(-1, 3)
    return (int(piece.get("NumberOfPoints")), int(piece.get("NumberOfCells")), pts,
            arrays("Cells"), arrays("PointData"), arrays("CellData"))


@pytest.mark.parametrize("kind,code,k", [("quad", 9, 4), ("triangle", 5, 3)])
def test_vtu_content(kind, code, k, tmp_path):
    m = sample_meshes()[kind]
    x, y = m.coords
    u = np.sin(np.pi * x) * np.exp(y) / 3.0
    grad = np.column_stack([x, y])
    flag = m.subdomain == 2
    path = write_vtu(m, tmp_path / "m.vtu", point_data={"u": u, "grad u": grad},
                     cell_data={"area": m.cell_areas(), "flag": flag})
    npts, ncells, pts, cells, pd, cd = parse_vtu(path)
    assert (npts, ncells) == (m.n_nodes, m.n_cells)
    np.testing.assert_array_equal(pts[:, :2], m.points)
    assert np.all(pts[:, 2] == 0)
    np.testing.assert_array_equal(cells["connectivity"].reshape(-1, k), m.cells)
    np.testing.assert_array_equal(cells["offsets"], k * np.arange(1, m.n_cells + 1))
    assert np.all(cells["types"] == code)
    np.testing.assert_array_equal(pd["u"], u)                # 17 знаков — без потерь
    np.testing.assert_array_equal(pd["grad u"], np.column_stack([grad, np.zeros(m.n_nodes)]))
    np.testing.assert_array_equal(cd["subdomain"], m.subdomain)
    np.testing.assert_array_equal(cd["area"], m.cell_areas())
    np.testing.assert_array_equal(cd["flag"], flag.astype(int))


def test_vtu_with_boundary_lines(tmp_path):
    m = sample_meshes()["triangle"]
    path = write_vtu(m, tmp_path / "b.vtu", include_boundary=True,
                     cell_data={"area": m.cell_areas()})
    _, ncells, _, cells, _, cd = parse_vtu(path)
    nb = m.boundary_edges.shape[0]
    assert ncells == m.n_cells + nb
    assert np.sum(cells["types"] == 3) == nb
    np.testing.assert_array_equal(cd["boundary_marker"][m.n_cells:], m.boundary_marker)
    assert np.all(cd["boundary_marker"][:m.n_cells] == 0)
    assert np.all(cd["subdomain"][m.n_cells:] == 0)
    assert np.all(np.isnan(cd["area"][m.n_cells:]))
    np.testing.assert_array_equal(cells["connectivity"][3 * m.n_cells:].reshape(-1, 2),
                                  m.boundary_edges)


def test_vtu_errors(tmp_path):
    m = sample_meshes()["quad"]
    with pytest.raises(ValueError, match="форма"):
        write_vtu(m, tmp_path / "a.vtu", point_data={"u": np.zeros(3)})
    with pytest.raises(ValueError, match="зарезервированы"):
        write_vtu(m, tmp_path / "a.vtu", cell_data={"subdomain": m.subdomain})
    with pytest.raises(ValueError, match="числовые"):
        write_vtu(m, tmp_path / "a.vtu", point_data={"u": np.array(["a"] * m.n_nodes)})
    with pytest.raises(ValueError):
        write_vtu(m, tmp_path / "a.vtk")
    write_vtu(m, tmp_path / "a.vtu")
    with pytest.raises(FileExistsError):
        write_vtu(m, tmp_path / "a.vtu")


def test_vtu_series(tmp_path):
    m = refine_uniform(sample_meshes()["triangle"])
    x, y = m.coords
    times = np.array([0.0, 0.05, 0.1])
    u = np.array([np.exp(-t) * np.sin(np.pi * x) for t in times])
    pvd = write_vtu_series(m, tmp_path / "series", times, {"u": u}, basename="u")
    root = ET.parse(pvd).getroot()
    sets = root.findall("./Collection/DataSet")
    assert [float(s.get("timestep")) for s in sets] == times.tolist()
    for n, s in enumerate(sets):
        _, _, _, _, pd, _ = parse_vtu(pvd.parent / s.get("file"))
        np.testing.assert_array_equal(pd["u"], u[n])
    with pytest.raises(FileExistsError):
        write_vtu_series(m, tmp_path / "series", times, {"u": u}, basename="u")
    with pytest.raises(ValueError, match="возрастать"):
        write_vtu_series(m, tmp_path / "s2", times[::-1], {"u": u})
    with pytest.raises(ValueError, match="первая размерность"):
        write_vtu_series(m, tmp_path / "s3", times[:2], {"u": u})
    with pytest.raises(ValueError, match="разделителей"):
        write_vtu_series(m, tmp_path / "s4", times, {"u": u}, basename="a/b")
    assert not (tmp_path / "s2").exists()
