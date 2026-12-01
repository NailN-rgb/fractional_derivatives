"""Программные проверки структуры Mesh2D, прямоугольных сеток и сохранения."""

import json

import numpy as np
import pytest

from src.mesh import (
    BOTTOM,
    LEFT,
    RIGHT,
    TOP,
    Mesh2D,
    MeshError,
    RectGrid2D,
    boundary_from_cells,
    from_axes,
    geometric_axis,
    load,
    load_mesh,
    load_rect_grid,
    rectangle,
    save,
    save_mesh,
    save_rect_grid,
)

SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])


def two_triangles(**over):
    data = dict(points=SQUARE, cells=[[0, 1, 2], [0, 2, 3]], cell_type="triangle",
                subdomain=[1, 1], boundary_edges=[[0, 1], [1, 2], [2, 3], [3, 0]],
                boundary_marker=[1, 2, 3, 4])
    data.update(over)
    return Mesh2D(**data)


def four_triangles():
    pts = np.vstack([SQUARE, [[0.5, 0.5]]])
    cells = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]
    return Mesh2D(points=pts, cells=cells, cell_type="triangle", subdomain=[1, 1, 2, 2],
                  boundary_edges=boundary_from_cells(np.array(cells)),
                  boundary_marker=[1, 2, 3, 4])


# --- Mesh2D: корректные сетки ----------------------------------------------

def test_valid_triangle_meshes():
    for mesh in (two_triangles(), four_triangles()):
        assert mesh.check() == []
        assert mesh.area() == pytest.approx(1.0, abs=1e-15)
        assert mesh.boundary_length() == pytest.approx(4.0, abs=1e-15)
        assert mesh.euler_characteristic() == 1
    m = four_triangles()
    assert m.interior_nodes().tolist() == [4]
    assert m.boundary_nodes().tolist() == [0, 1, 2, 3]
    np.testing.assert_allclose(m.cell_centroids()[0], [0.5, 0.5 / 3])
    q = m.quality()
    assert q.min_angle == pytest.approx(45.0) and q.max_angle == pytest.approx(90.0)
    assert q.h_max == pytest.approx(1.0) and q.max_edge_ratio == pytest.approx(np.sqrt(2))


def test_edges_unique_and_counts():
    edges, cell_edges, counts = four_triangles().edges()
    assert edges.shape == (8, 2)
    assert cell_edges.shape == (4, 3)
    assert sorted(counts.tolist()) == [1] * 4 + [2] * 4


def test_mesh_with_hole_has_euler_zero():
    grid = rectangle(3.0, 3.0, 3, 3).to_mesh()
    keep = np.arange(grid.n_cells) != 4                      # убрать центральную ячейку
    cells = grid.cells[keep]
    mesh = Mesh2D(points=grid.points, cells=cells, cell_type="quad",
                  subdomain=np.ones(cells.shape[0]),
                  boundary_edges=boundary_from_cells(cells),
                  boundary_marker=np.ones(16))
    assert mesh.check() == []
    assert mesh.euler_characteristic() == 0
    assert mesh.area() == pytest.approx(8.0)
    assert mesh.boundary_length() == pytest.approx(16.0)


def test_arrays_are_read_only_and_copied():
    pts = SQUARE.copy()
    mesh = two_triangles(points=pts)
    pts[0, 0] = 99.0
    assert mesh.points[0, 0] == 0.0
    with pytest.raises(ValueError):
        mesh.points[0, 0] = 1.0
    assert mesh.coords[0].shape == (4,) and mesh.n_dof == 4


# --- Mesh2D: обнаружение ошибок --------------------------------------------

@pytest.mark.parametrize("over, fragment", [
    (dict(cells=[[0, 2, 1], [0, 2, 3]]), "часовой"),
    (dict(cells=[[0, 1, 5], [0, 2, 3]]), "вне диапазона"),
    (dict(cells=[[0, 1, 1], [0, 2, 3]]), "повторяющуюся"),
    (dict(boundary_edges=[[1, 0], [2, 1], [3, 2], [0, 3]]), "справа"),
    (dict(boundary_edges=[[0, 1], [1, 2], [2, 3]], boundary_marker=[1, 2, 3]), "число граничных"),
    (dict(boundary_edges=[[0, 1], [1, 2], [2, 3], [0, 2]]), "не совпадают"),
    (dict(points=np.vstack([SQUARE, [[2.0, 2.0]]])), "неиспользуемые"),
])
def test_check_detects_defects(over, fragment):
    problems = two_triangles(**over).check()
    assert any(fragment in p for p in problems), problems
    with pytest.raises(MeshError):
        two_triangles(**over).validate()


def test_check_detects_duplicate_nodes_and_nonconvex_quad():
    pts = np.vstack([SQUARE, [[1.0, 0.0]]])
    dup = Mesh2D(points=pts, cells=[[0, 1, 2], [0, 2, 3], [4, 2, 0]], cell_type="triangle",
                 subdomain=[1, 1, 1], boundary_edges=[[0, 1]], boundary_marker=[1])
    assert any("совпадающие" in p for p in dup.check())
    dart = np.array([[0.0, 0.0], [2.0, 0.0], [0.5, 0.5], [0.0, 2.0]])
    quad = Mesh2D(points=dart, cells=[[0, 1, 2, 3]], cell_type="quad", subdomain=[1],
                  boundary_edges=[[0, 1], [1, 2], [2, 3], [3, 0]], boundary_marker=[1] * 4)
    assert any("невыпуклы" in p for p in quad.check())


def test_check_detects_inconsistent_neighbours_and_edge_in_three_cells():
    pts = np.array([[0, 0], [1, 0], [0.5, 1], [0.5, -1], [1.5, 0.5]], float)
    fan = Mesh2D(points=pts, cells=[[0, 1, 2], [1, 0, 3], [0, 1, 4]], cell_type="triangle",
                 subdomain=[1, 1, 1], boundary_edges=[[0, 1]], boundary_marker=[1])
    assert any("более чем двум" in p for p in fan.check())


def test_constructor_rejects_bad_shapes():
    with pytest.raises(MeshError):
        two_triangles(cell_type="hex")
    with pytest.raises(MeshError):
        two_triangles(cells=[[0, 1, 2, 3]])
    with pytest.raises(MeshError):
        two_triangles(subdomain=[1])
    with pytest.raises(MeshError):
        two_triangles(boundary_marker=[1, 2])


# --- RectGrid2D -------------------------------------------------------------

def test_rectangle_numbering_and_coords():
    g = rectangle(2.0, 1.0, 4, 2, origin=(1.0, -1.0))
    assert (g.nx, g.ny, g.n_dof, g.n_cells, g.shape) == (4, 2, 15, 8, (5, 3))
    assert g.bounds == (1.0, 3.0, -1.0, 0.0)
    assert g.spacing == pytest.approx((0.5, 0.5)) and g.is_uniform
    X, Y = g.coords
    for i in range(5):
        for j in range(3):
            k = g.index(i, j)
            assert k == i + 5 * j
            assert (X[k], Y[k]) == (g.x[i], g.y[j])
            assert g.ij(k) == (i, j)
    np.testing.assert_array_equal(g.to_array(X)[:, 0], g.x)
    np.testing.assert_array_equal(g.to_array(Y)[0, :], g.y)
    u = np.arange(g.n_dof, dtype=float)
    np.testing.assert_array_equal(g.from_array(g.to_array(u)), u)
    with pytest.raises(ValueError):
        g.to_array(np.zeros(3))


def test_kronecker_ordering_matches_numbering():
    """При нумерации x-быстрее kron(I_y, A_x) действует вдоль оси x."""
    g = from_axes(np.array([0.0, 0.3, 0.5, 1.0]), np.array([0.0, 0.4, 1.0]))
    Ax = np.diag(np.arange(1.0, 5.0)) + np.diag(np.ones(3), 1)
    Ay = np.diag([7.0, 8.0, 9.0]) + np.diag(np.ones(2), -1)
    X, Y = g.coords
    u = np.sin(X) + Y**2 + X * Y
    U = g.to_array(u)
    np.testing.assert_allclose(g.to_array(np.kron(np.eye(3), Ax) @ u), Ax @ U)
    np.testing.assert_allclose(g.to_array(np.kron(Ay, np.eye(4)) @ u), U @ Ay.T)


def test_sides_boundary_and_interior():
    g = rectangle(1.0, 1.0, 3, 2)
    assert g.side_nodes(BOTTOM).tolist() == [0, 1, 2, 3]
    assert g.side_nodes(RIGHT).tolist() == [3, 7, 11]
    assert g.side_nodes(TOP).tolist() == [11, 10, 9, 8]
    assert g.side_nodes(LEFT).tolist() == [8, 4, 0]
    b, i = g.boundary_nodes(), g.interior_nodes()
    assert i.tolist() == [5, 6]
    assert np.union1d(b, i).tolist() == list(range(g.n_dof))
    assert np.intersect1d(b, i).size == 0
    assert g.boundary_mask().sum() == b.size
    with pytest.raises(ValueError):
        g.side_nodes(5)


def test_to_mesh_is_valid_and_consistent():
    g = from_axes(geometric_axis(0.0, 2.0, 5, 0.2), geometric_axis(-1.0, 1.0, 4, 3.0, symmetric=True))
    m = g.to_mesh()
    assert m.check() == []
    assert m.cell_type == "quad" and m.n_nodes == g.n_dof and m.n_cells == g.n_cells
    np.testing.assert_array_equal(m.cells[0], [0, 1, 7, 6])
    np.testing.assert_array_equal(np.unique(m.boundary_nodes()), g.boundary_nodes())
    for side in (BOTTOM, RIGHT, TOP, LEFT):
        np.testing.assert_array_equal(m.boundary_nodes(side), g.boundary_nodes(side))
    np.testing.assert_array_equal(np.sort(m.interior_nodes()), np.sort(g.interior_nodes()))
    assert m.metadata["generator"] == "RectGrid2D"
    with pytest.raises(ValueError):
        g.to_mesh("hexagon")


def test_subdomain_labels_from_centroids():
    g = rectangle(2.0, 1.0, 4, 2)
    m = g.to_mesh(subdomain=lambda x, y: np.where(x < 1.0, 1, 2))
    assert m.subdomain.tolist() == [1, 1, 2, 2, 1, 1, 2, 2]
    assert m.area() == pytest.approx(2.0)
    assert m.cell_areas()[m.subdomain == 2].sum() == pytest.approx(1.0)


def test_axis_validation():
    with pytest.raises(ValueError):
        RectGrid2D(x=[0.0, 0.5, 0.5, 1.0], y=[0.0, 1.0])
    with pytest.raises(ValueError):
        RectGrid2D(x=[0.0], y=[0.0, 1.0])
    with pytest.raises(ValueError):
        RectGrid2D(x=[0.0, np.nan], y=[0.0, 1.0])
    with pytest.raises(ValueError):
        rectangle(1.0, 1.0, 0, 2)
    with pytest.raises(ValueError):
        geometric_axis(0.0, 1.0, 4, -1.0)
    with pytest.raises(ValueError):
        g = rectangle(1.0, 1.0, 2, 2)
        g.refine(0)


def test_geometric_axis_properties():
    a = geometric_axis(1.0, 3.0, 6, 0.1)
    h = np.diff(a)
    assert a[0] == 1.0 and a[-1] == 3.0
    assert h[-1] / h[0] == pytest.approx(0.1)
    np.testing.assert_allclose(h[1:] / h[:-1], 0.1 ** (1 / 5))
    np.testing.assert_allclose(geometric_axis(0.0, 1.0, 4, 1.0), np.linspace(0, 1, 5))
    for n in (6, 7):
        s = geometric_axis(0.0, 1.0, n, 4.0, symmetric=True)
        np.testing.assert_allclose(np.diff(s), np.diff(s)[::-1])   # симметрия
        np.testing.assert_allclose(s + s[::-1], 1.0)
        assert np.diff(s).max() / np.diff(s).min() == pytest.approx(4.0)


def test_refine_is_nested():
    g = from_axes(geometric_axis(0.0, 1.0, 3, 0.5), np.array([0.0, 0.2, 1.0]))
    r = g.refine()
    assert (r.nx, r.ny) == (6, 4)
    np.testing.assert_array_equal(r.x[::2], g.x)
    np.testing.assert_array_equal(r.y[::2], g.y)
    np.testing.assert_allclose(r.hx.reshape(-1, 2), np.repeat(g.hx[:, None] / 2, 2, axis=1))
    assert g.refine(3).nx == 9


# --- Сохранение -------------------------------------------------------------

def assert_same_mesh(a: Mesh2D, b: Mesh2D):
    for name in ("points", "cells", "subdomain", "boundary_edges", "boundary_marker"):
        x, y = getattr(a, name), getattr(b, name)
        assert x.dtype == y.dtype
        np.testing.assert_array_equal(x, y)
    assert a.cell_type == b.cell_type and dict(a.metadata) == dict(b.metadata)


def test_mesh_roundtrip_is_bitwise(tmp_path):
    g = from_axes(geometric_axis(0.0, np.pi, 7, 0.137), np.sqrt(np.linspace(0.0, 2.0, 5)))
    mesh = g.to_mesh(subdomain=lambda x, y: 1 + (y > 0.7))
    path = save_mesh(mesh, tmp_path / "sub" / "m.npz")
    assert path.exists()
    loaded = load_mesh(path)
    assert_same_mesh(mesh, loaded)
    assert loaded.points.tobytes() == mesh.points.tobytes()
    tri = four_triangles()
    assert_same_mesh(tri, load(save(tri, tmp_path / "t.npz")))


def test_rect_grid_roundtrip(tmp_path):
    g = from_axes(geometric_axis(0.0, 1.0, 5, 0.3), [0.0, 0.1, 1.0])
    loaded = load_rect_grid(save_rect_grid(g, tmp_path / "g.npz"))
    assert isinstance(loaded, RectGrid2D)
    assert loaded.x.tobytes() == g.x.tobytes() and loaded.y.tobytes() == g.y.tobytes()
    with pytest.raises(MeshError):
        load_mesh(tmp_path / "g.npz")
    assert isinstance(load(save(g, tmp_path / "g2.npz")), RectGrid2D)


def test_save_does_not_overwrite_by_default(tmp_path):
    path = tmp_path / "m.npz"
    save(two_triangles(), path)
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        save(four_triangles(), path)
    assert path.read_bytes() == before
    save(four_triangles(), path, overwrite=True)
    assert load_mesh(path).n_cells == 4
    assert sorted(p.name for p in tmp_path.iterdir()) == ["m.npz"]      # нет временных файлов


def test_save_errors(tmp_path):
    with pytest.raises(ValueError):
        save(two_triangles(), tmp_path / "m.txt")
    with pytest.raises(TypeError):
        save(object(), tmp_path / "x.npz")
    bad_meta = two_triangles(metadata={"f": object()})
    with pytest.raises(ValueError):
        save(bad_meta, tmp_path / "meta.npz")
    assert not (tmp_path / "meta.npz").exists()


def test_load_rejects_foreign_newer_and_invalid_files(tmp_path):
    np.savez(tmp_path / "foreign.npz", a=np.zeros(3))
    with pytest.raises(MeshError, match="не является"):
        load(tmp_path / "foreign.npz")
    np.savez(tmp_path / "new.npz", format=np.array("fracdiff-mesh2d"), version=np.array(99))
    with pytest.raises(MeshError, match="новее"):
        load(tmp_path / "new.npz")
    broken = two_triangles(boundary_edges=[[1, 0], [2, 1], [3, 2], [0, 3]])
    save(broken, tmp_path / "broken.npz")
    with pytest.raises(MeshError):
        load_mesh(tmp_path / "broken.npz")
    assert load_mesh(tmp_path / "broken.npz", validate=False).n_cells == 2
    with np.load(tmp_path / "broken.npz", allow_pickle=False) as data:
        assert json.loads(str(data["metadata"])) == {}


def test_plot_mesh_smoke():
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    from src.viz.mesh_plot import plot_mesh
    mesh = rectangle(2.0, 1.0, 4, 2).to_mesh(subdomain=lambda x, y: 1 + (x > 1))
    ax = plot_mesh(mesh, node_labels=True, cell_labels=True)
    assert len(ax.collections) == 1 + 4
    plt.close(ax.figure)


# --- инвариантность к сдвигу области ----------------------------------------

@pytest.mark.parametrize("shift", [1e3, 1e6])
def test_geometry_is_translation_invariant(shift, tmp_path):
    """Площади, центры и ориентация не портятся при сдвиге далеко от начала.

    Допуск: координаты около shift представлены с шагом ~shift·2.2e-16,
    что даёт относительную ошибку площади ячейки 1e-7 при h=0.01, shift=1e6.
    """
    base = rectangle(1.0, 1.0, 100, 100).to_mesh("triangle", diagonal="alternate")
    moved = rectangle(1.0, 1.0, 100, 100, origin=(shift, shift)).to_mesh(
        "triangle", diagonal="alternate")
    a0, a1 = base.signed_cell_areas(), moved.signed_cell_areas()
    assert np.all(a1 > 0)
    np.testing.assert_allclose(a1, a0, rtol=1e-7)
    assert moved.area() == pytest.approx(1.0, rel=1e-12)
    np.testing.assert_allclose(moved.cell_centroids() - shift, base.cell_centroids(), atol=1e-9)
    assert moved.check() == []
    q0, q1 = base.quality(), moved.quality()
    assert q1.min_angle == pytest.approx(q0.min_angle, abs=1e-5)
    from src.mesh import read_msh, write_msh
    r = read_msh(write_msh(moved, tmp_path / "moved.msh"))
    np.testing.assert_array_equal(r.cells, moved.cells)      # ни один элемент не перевёрнут
