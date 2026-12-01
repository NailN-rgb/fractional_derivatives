"""Треугольные сетки: разбиение прямоугольной сетки, измельчение, Triangle.

Математические критерии (параметры зафиксированы в тестах):
* площадь и длины граничных сегментов многоугольных областей совпадают
  с точными (допуск 1e-12); V−E+F = 1 без отверстий, 0 с одним отверстием;
* Triangle: все углы ≥ min_angle, площади ≤ max_area;
* красное измельчение сохраняет углы (1e-9°) и уменьшает h_max ровно вдвое;
* формула степени 5 точна для x^a y^b, a+b ≤ 5 (допуск 1e-12);
* узловая P1-интерполяция f=sin(πx)sin(πy)e^{x/2}: на вложенных сетках
  порядок L2 в [1.9, 2.1], H1 в [0.95, 1.05] на последнем уровне; на
  независимых сетках Triangle (h = 0.2 … 0.025) наклон по МНК L2 в
  [1.8, 2.2], H1 в [0.85, 1.15].
"""

import sys

import numpy as np
import pytest

from src.mesh import (MeshError, PlanarDomain, circle_points, load_mesh, polygon_area,
                      rectangle, refine_uniform, save_mesh)
from src.verification.mesh2d import (integrate, interpolation_errors, observed_orders,
                                     triangle_quadrature)
from tests.test_mesh2d_math import f, grad_f

DIAGONALS = ["right", "left", "alternate", "crossed"]
L_SHAPE = [[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]]


def needs_triangle():
    return pytest.importorskip("triangle")


def hole_domain():
    return (PlanarDomain.rectangle(0, 2, 0, 1)
            .with_hole(circle_points((0.5, 0.5), 0.25, 24), marker=5)
            .with_interface([[1, 0], [1, 1]])
            .with_region(0.1, 0.1, 1).with_region(1.5, 0.5, 2))


# --- разбиение прямоугольной сетки -----------------------------------------

@pytest.mark.parametrize("diagonal", DIAGONALS)
def test_rect_split_valid(diagonal):
    g = rectangle(2.0, 1.5, 4, 3)
    sub = lambda x, y: np.where(x < 1.0, 1, 2)
    m = g.to_mesh("triangle", diagonal=diagonal, subdomain=sub)
    per = 4 if diagonal == "crossed" else 2
    assert m.check() == []
    assert m.n_cells == per * g.n_cells
    assert m.n_nodes == g.n_dof + (g.n_cells if diagonal == "crossed" else 0)
    assert m.area() == pytest.approx(3.0, rel=1e-14)
    assert m.euler_characteristic() == 1
    q = g.to_mesh(subdomain=sub)
    np.testing.assert_array_equal(m.boundary_edges, q.boundary_edges)
    np.testing.assert_array_equal(m.boundary_marker, q.boundary_marker)
    np.testing.assert_array_equal(m.subdomain, np.repeat(q.subdomain, per))
    np.testing.assert_allclose(m.cell_areas().reshape(-1, per).sum(axis=1), q.cell_areas())
    assert m.metadata["diagonal"] == diagonal


def test_rect_split_patterns():
    g = rectangle(1.0, 1.0, 2, 2)
    assert rectangle(1.0, 1.0, 1, 1).to_mesh("triangle").cells.tolist() == [[0, 1, 3], [0, 3, 2]]
    assert rectangle(1.0, 1.0, 1, 1).to_mesh("triangle", diagonal="left").cells.tolist() == \
        [[0, 1, 2], [1, 3, 2]]
    alt = g.to_mesh("triangle", diagonal="alternate")
    np.testing.assert_array_equal(alt.cells[0:2], g.to_mesh("triangle").cells[0:2])
    np.testing.assert_array_equal(alt.cells[2:4],
                                  g.to_mesh("triangle", diagonal="left").cells[2:4])
    crossed = g.to_mesh("triangle", diagonal="crossed")
    np.testing.assert_allclose(crossed.points[g.n_dof:], g.to_mesh().cell_centroids())
    with pytest.raises(ValueError):
        g.to_mesh("triangle", diagonal="zigzag")


# --- измельчение --------------------------------------------------------------

@pytest.mark.parametrize("cell_type,diagonal", [("triangle", d) for d in DIAGONALS] + [("quad", "right")])
def test_refine_uniform_structure(cell_type, diagonal):
    m = rectangle(2.0, 1.0, 3, 2).to_mesh(cell_type, diagonal=diagonal,
                                         subdomain=lambda x, y: 1 + (y > 0.5))
    r = refine_uniform(m)
    n_edges = m.edges()[0].shape[0]
    assert r.check() == []
    assert r.n_nodes == m.n_nodes + n_edges + (m.n_cells if cell_type == "quad" else 0)
    assert r.n_cells == 4 * m.n_cells
    np.testing.assert_array_equal(r.points[:m.n_nodes], m.points)        # вложенность
    np.testing.assert_array_equal(r.subdomain, np.repeat(m.subdomain, 4))
    np.testing.assert_array_equal(r.boundary_marker, np.repeat(m.boundary_marker, 2))
    np.testing.assert_allclose(r.cell_areas().reshape(-1, 4).sum(axis=1), m.cell_areas())
    assert r.metadata["refinements"] == 1
    assert refine_uniform(m, 2).metadata["refinements"] == 2
    assert refine_uniform(m, 0) is m
    with pytest.raises(ValueError):
        refine_uniform(m, -1)


def test_quad_refine_matches_rect_grid_refine():
    g = rectangle(2.0, 1.0, 3, 2)
    a, b = refine_uniform(g.to_mesh()), g.refine().to_mesh()
    key = lambda p: np.unique(np.round(p, 13), axis=0)
    np.testing.assert_array_equal(key(a.points), key(b.points))
    np.testing.assert_allclose(np.sort(a.cell_areas()), np.sort(b.cell_areas()))


# --- описание области -------------------------------------------------------

def test_planar_domain_construction():
    d = PlanarDomain.polygon(L_SHAPE)
    assert d.segment_markers.tolist() == [1, 2, 3, 4, 5, 6]
    assert d.segments.tolist()[-1] == [5, 0]
    assert PlanarDomain.rectangle(0, 1, 0, 1).segment_markers.tolist() == [1, 2, 3, 4]
    assert PlanarDomain.polygon(L_SHAPE, 7).segment_markers.tolist() == [7] * 6
    assert polygon_area(L_SHAPE) == pytest.approx(3.0)
    with pytest.raises(MeshError):
        PlanarDomain.polygon(L_SHAPE[::-1])                    # по часовой стрелке
    with pytest.raises(MeshError):
        PlanarDomain.polygon([[0, 0], [1, 0]])
    with pytest.raises(MeshError):
        PlanarDomain.polygon(L_SHAPE, 0)
    with pytest.raises(MeshError):
        PlanarDomain.rectangle(0, 1, 0, 1).with_hole(circle_points((0.5, 0.5), 0.1, 6), marker=0)
    with pytest.raises(MeshError):
        PlanarDomain.rectangle(0, 1, 0, 1).with_region(0.5, 0.5, 0)
    with pytest.raises(MeshError):
        PlanarDomain(vertices=[[0, 0], [1, 0]], segments=[[0, 2]], segment_markers=[1])
    h = hole_domain()
    assert h.hole_points.shape == (1, 2) and h.regions.shape == (2, 3)
    np.testing.assert_allclose(h.hole_points[0], [0.5, 0.5], atol=1e-14)


# --- Triangle ---------------------------------------------------------------

def test_triangulate_l_shape():
    needs_triangle()
    from src.mesh import triangulate
    m = triangulate(PlanarDomain.polygon(L_SHAPE), max_area=0.01, min_angle=30.0)
    assert m.check() == [] and m.cell_type == "triangle"
    assert m.area() == pytest.approx(3.0, rel=1e-12)
    assert m.euler_characteristic() == 1
    for marker, length in zip(range(1, 7), [2, 1, 1, 1, 1, 2]):
        assert m.boundary_length(marker) == pytest.approx(length, rel=1e-12)
    assert m.quality().min_angle >= 30.0 - 1e-9
    assert m.cell_areas().max() <= 0.01 * (1 + 1e-12)
    assert np.all(m.subdomain == 1)
    assert m.metadata["generator"] == "triangle"


def test_triangulate_hole_interface_and_regions():
    needs_triangle()
    from src.mesh import triangulate
    hole = circle_points((0.5, 0.5), 0.25, 24)
    m = triangulate(hole_domain(), h=0.08)
    assert m.check() == []
    assert m.euler_characteristic() == 0
    assert m.area() == pytest.approx(2.0 - polygon_area(hole), rel=1e-12)
    perim = 24 * 2 * 0.25 * np.sin(np.pi / 24)
    assert m.boundary_length(5) == pytest.approx(perim, rel=1e-12)
    assert m.boundary_length(1) == pytest.approx(2.0, rel=1e-12)
    a = m.cell_areas()
    assert a[m.subdomain == 2].sum() == pytest.approx(1.0, rel=1e-12)
    assert a[m.subdomain == 1].sum() == pytest.approx(1.0 - polygon_area(hole), rel=1e-12)
    # Граница раздела x=1 представлена рёбрами: элементы не пересекают её.
    xs = m.points[m.cells][..., 0]
    sub2 = m.subdomain == 2
    assert np.all(xs[sub2] >= 1.0 - 1e-14) and np.all(xs[~sub2] <= 1.0 + 1e-14)
    assert m.quality().min_angle >= 30.0 - 1e-9


def test_triangulate_is_deterministic_and_saved(tmp_path):
    needs_triangle()
    from src.mesh import triangulate
    a = triangulate(hole_domain(), h=0.1)
    b = triangulate(hole_domain(), h=0.1)
    np.testing.assert_array_equal(a.points, b.points)
    np.testing.assert_array_equal(a.cells, b.cells)
    c = load_mesh(save_mesh(a, tmp_path / "tri.npz"))
    np.testing.assert_array_equal(c.cells, a.cells)
    assert c.metadata == a.metadata


def test_triangulate_argument_errors():
    needs_triangle()
    from src.mesh import triangulate
    d = PlanarDomain.polygon(L_SHAPE)
    with pytest.raises(ValueError):
        triangulate(d, h=0.1, max_area=0.01)
    with pytest.raises(ValueError):
        triangulate(d, h=-1.0)
    with pytest.raises(ValueError):
        triangulate(d, min_angle=40.0)
    partial = PlanarDomain.rectangle(0, 2, 0, 1).with_interface([[1, 0], [1, 1]]).with_region(0.5, 0.5, 1)
    with pytest.raises(MeshError, match="подобласть"):
        triangulate(partial, h=0.2)


def test_missing_library_message(monkeypatch):
    from src.mesh import triangulate
    monkeypatch.setitem(sys.modules, "triangle", None)
    with pytest.raises(ImportError, match="--extra mesh"):
        triangulate(PlanarDomain.polygon(L_SHAPE))


def test_refined_triangle_mesh_keeps_markers_and_regions():
    needs_triangle()
    from src.mesh import triangulate
    m = triangulate(hole_domain(), h=0.15)
    r = refine_uniform(m)
    assert r.check() == []
    for k in range(1, 6):
        assert r.boundary_length(k) == pytest.approx(m.boundary_length(k), rel=1e-12)
    for s in (1, 2):
        assert r.cell_areas()[r.subdomain == s].sum() == \
            pytest.approx(m.cell_areas()[m.subdomain == s].sum(), rel=1e-12)


# --- математические проверки ------------------------------------------------

def _meshes():
    meshes = {d: rectangle(2.0, 1.5, 4, 3).to_mesh("triangle", diagonal=d) for d in DIAGONALS}
    try:
        from src.mesh import triangulate
        import triangle  # noqa: F401
        meshes["L-shape"] = triangulate(PlanarDomain.polygon(L_SHAPE), h=0.3)
    except ImportError:
        pass
    return meshes


def _exact_monomial(name, a, b):
    I = lambda lo, hi, p: (hi ** (p + 1) - lo ** (p + 1)) / (p + 1)
    if name == "L-shape":
        return I(0, 2, a) * I(0, 1, b) + I(0, 1, a) * I(1, 2, b)
    return I(0, 2, a) * I(0, 1.5, b)


@pytest.mark.parametrize("name", list(_meshes()))
def test_degree5_rule_is_exact(name):
    m = _meshes()[name]
    for a in range(6):
        for b in range(6 - a):
            got = integrate(m, lambda x, y: x**a * y**b, degree=5)
            assert got == pytest.approx(_exact_monomial(name, a, b), rel=1e-12), (a, b)
    # Формула степени 2 точна до степени 2 и не точна для x^3 (тест различает формулы).
    assert integrate(m, lambda x, y: x * y, degree=2) == pytest.approx(_exact_monomial(name, 1, 1), rel=1e-12)
    assert abs(integrate(m, lambda x, y: x**4, degree=2) - _exact_monomial(name, 4, 0)) > 1e-8
    pts, w = triangle_quadrature(m, 5)
    assert w.sum() == pytest.approx(m.area(), rel=1e-14)


@pytest.mark.parametrize("name", list(_meshes()))
def test_red_refinement_preserves_angles_and_halves_h(name):
    m = _meshes()[name]
    q0 = m.quality()
    r = refine_uniform(m, 2)
    q2 = r.quality()
    assert q2.min_angle == pytest.approx(q0.min_angle, abs=1e-9)
    assert q2.max_angle == pytest.approx(q0.max_angle, abs=1e-9)
    assert q0.h_max / q2.h_max == pytest.approx(4.0, rel=1e-12)
    assert r.area() == pytest.approx(m.area(), rel=1e-13)
    assert r.boundary_length() == pytest.approx(m.boundary_length(), rel=1e-13)


@pytest.mark.parametrize("name", list(_meshes()))
def test_p1_interpolation_orders_nested(name):
    m = _meshes()[name]
    h, e0, e1 = [], [], []
    for _ in range(4):
        a, b = interpolation_errors(m, f, grad_f)
        h.append(m.quality().h_max)
        e0.append(a)
        e1.append(b)
        m = refine_uniform(m)
    p0, p1 = observed_orders(h, e0), observed_orders(h, e1)
    assert 1.9 <= p0[-1] <= 2.1, p0
    assert 0.95 <= p1[-1] <= 1.05, p1


def test_p1_interpolation_orders_on_independent_triangle_meshes():
    needs_triangle()
    from src.mesh import triangulate
    hs = np.array([0.2, 0.1, 0.05, 0.025])
    e = np.array([interpolation_errors(triangulate(PlanarDomain.polygon(L_SHAPE), h=h), f, grad_f)
                  for h in hs])
    s0 = np.polyfit(np.log(hs), np.log(e[:, 0]), 1)[0]
    s1 = np.polyfit(np.log(hs), np.log(e[:, 1]), 1)[0]
    assert 1.8 <= s0 <= 2.2, s0
    assert 0.85 <= s1 <= 1.15, s1


def test_p1_interpolation_exact_for_linear_function():
    m = _meshes()["alternate"]
    e0, e1 = interpolation_errors(m, lambda x, y: 1 + 2 * x - 3 * y, lambda x, y: (2 + 0 * x, -3 + 0 * y))
    assert e0 < 1e-13 and e1 < 1e-12


# --- привязка точек интерфейса к вершинам и сегментам -----------------------

def _arc(center, r, a0, a1, n):
    t = np.linspace(a0, a1, n)
    return np.column_stack([center[0] + r * np.cos(t), center[1] + r * np.sin(t)])


def test_interface_endpoint_rounding_is_snapped_onto_sides():
    """Концы дуги, вычисленные через cos/sin, лежат вне сторон на ~1e-16."""
    arc = _arc((1, 1), 0.6, -1.5 * np.pi, 0.0, 10)
    assert arc[0, 0] != 1.0                                  # ошибка округления есть
    d = PlanarDomain.polygon(L_SHAPE).with_interface(arc)
    assert d.vertices.shape[0] == 6 + 10
    p0, p1 = d.vertices[6], d.vertices[-1]
    assert p0[0] == 1.0 and p1[1] == 1.0                     # точно на x=1 и y=1
    # Стороны 3 (y=1) и 4 (x=1) разделены точками дуги, номера сохранены.
    assert d.segment_markers.tolist().count(3) == 2
    assert d.segment_markers.tolist().count(4) == 2
    assert (d.segment_markers == 0).sum() == 9


def test_snapped_interface_gives_valid_quality_mesh():
    needs_triangle()
    from src.mesh import triangulate
    d = PlanarDomain.polygon(L_SHAPE)
    for r in (0.6, 0.3, 0.15, 0.075):
        d = d.with_interface(_arc((1, 1), r, -1.5 * np.pi, 0.0, 12))
    m = triangulate(d, max_area=0.01, min_angle=28.0)
    assert m.check() == []
    assert m.quality().min_angle >= 28.0 - 1e-9
    assert m.area() == pytest.approx(3.0, rel=1e-12)
    assert m.euler_characteristic() == 1
    for marker, length in zip(range(1, 7), [2, 1, 1, 1, 1, 2]):
        assert m.boundary_length(marker) == pytest.approx(length, rel=1e-12)


def test_without_snapping_the_rounding_breaks_the_mesh():
    """Регрессия: без привязки Triangle создаёт вырожденные элементы."""
    needs_triangle()
    from src.mesh import triangulate
    arc = _arc((1, 1), 0.6, -1.5 * np.pi, 0.0, 10)
    d = PlanarDomain.polygon(L_SHAPE).with_interface(arc, snap_tol=0.0)
    with pytest.raises(MeshError):
        triangulate(d, max_area=0.01, min_angle=28.0)


def test_snap_to_existing_vertex_and_slanted_segment():
    tri = PlanarDomain.polygon([[0, 0], [1, 0], [0, 1]], [1, 2, 3])
    # Конец у вершины (1, 0) с погрешностью 1e-13 — берётся сама вершина.
    d = tri.with_interface([[0.2, 0.2], [1.0 + 1e-13, -1e-13]])
    assert d.vertices.shape[0] == 4
    assert d.segments.tolist()[-1] == [3, 1]
    # Точка на гипотенузе x+y=1 с ошибкой округления — сегмент 2 делится.
    q = np.array([0.3, 0.7]) + np.array([1e-15, 2e-15])
    d2 = tri.with_interface([[0.1, 0.1], q])
    assert d2.segment_markers.tolist().count(2) == 2
    new = d2.vertices[3 + 1]
    assert abs(new.sum() - 1.0) < 1e-15
    # Точка дальше допуска не привязывается.
    far = tri.with_interface([[0.1, 0.1], [0.5, 0.5 - 1e-6]])
    assert far.segment_markers.tolist().count(2) == 1
    np.testing.assert_array_equal(far.vertices[-1], [0.5, 0.5 - 1e-6])


def test_snapped_slanted_split_triangulates_with_exact_lengths():
    needs_triangle()
    from src.mesh import triangulate
    tri = PlanarDomain.polygon([[0, 0], [1, 0], [0, 1]], [1, 2, 3])
    t = np.linspace(0, 1, 7)
    line = np.column_stack([0.1 + 0.2 * t, 0.1 + 0.6 * t])
    line[-1] = [0.3 + 1e-15, 0.7 + 2e-15]                  # конец рядом с x+y=1, но не на ней
    assert line[-1].sum() != 1.0
    m = triangulate(tri.with_interface(line), max_area=0.002, min_angle=25.0)
    assert m.check() == []
    assert m.area() == pytest.approx(0.5, rel=1e-12)
    assert m.boundary_length(2) == pytest.approx(np.sqrt(2), rel=1e-12)


def test_interface_degenerate_parts_are_dropped():
    d0 = PlanarDomain.rectangle(0, 1, 0, 1)
    # Интерфейс вдоль существующей стороны и с повторной точкой.
    d = d0.with_interface([[0, 0], [1e-14, 0], [1, 0]])
    np.testing.assert_array_equal(d.segments, d0.segments)
    np.testing.assert_array_equal(d.vertices, d0.vertices)
    with pytest.raises(ValueError):
        d0.with_interface([[0, 0.5], [1, 0.5]], snap_tol=-1)
    with pytest.raises(MeshError):
        d0.with_interface([[0, 0.5], [np.nan, 0.5]])


# --- замыкание многоугольника и сдвиг области (замечание ревью PR #2) --------

def test_translated_rectangle_keeps_all_vertices():
    d = PlanarDomain.rectangle(1_000_000, 1_000_001, 1_000_000, 1_000_001)
    assert d.vertices.shape == (4, 2)
    assert d.segment_markers.tolist() == [1, 2, 3, 4]


def test_small_polygon_far_from_origin_keeps_area():
    sq = [[1000, 1000], [1000.001, 1000], [1000.001, 1000.001], [1000, 1000.001]]
    assert PlanarDomain.polygon(sq).vertices.shape == (4, 2)
    assert polygon_area(sq) == pytest.approx(1e-6, rel=1e-9)


def test_closing_vertex_dropped_relative_to_polygon_size():
    for shift in (0.0, 1e6):
        pts = circle_points((shift, shift), 0.5, 16)
        closed = np.vstack([pts, pts[0] + [1e-16 * max(shift, 1.0), 0]])   # «шум» замыкания
        exact = np.vstack([pts, pts[0]])
        assert PlanarDomain.polygon(exact).vertices.shape == (16, 2)
        assert PlanarDomain.polygon(closed).vertices.shape == (16, 2)
        assert polygon_area(exact) == pytest.approx(polygon_area(pts), rel=1e-9)
    # Вершина, отличная от первой больше допуска, сохраняется.
    tri = [[0, 0], [1, 0], [0, 1], [1e-9, 0]]
    assert PlanarDomain.polygon(tri).vertices.shape == (4, 2)


def test_triangulate_translated_domain():
    needs_triangle()
    from src.mesh import triangulate
    shift = 1e6
    base = triangulate(PlanarDomain.polygon(L_SHAPE), h=0.2)
    moved = triangulate(PlanarDomain.polygon(np.array(L_SHAPE, float) + shift), h=0.2)
    assert moved.check() == []
    assert moved.area() == pytest.approx(3.0, rel=1e-9)
    assert moved.n_cells == base.n_cells
    assert moved.quality().min_angle >= 30.0 - 1e-5
