"""Математические проверки четырёхугольных сеток.

Модельные задачи и критерии:
* точная площадь, периметр, длины сторон и V−E+F=1 для прямоугольника;
* точное интегрирование многочленов x^a y^b (a, b ≤ 3) формулой Гаусса 2×2
  на равномерной, неравномерной и возмущённой сетках (допуск 1e-12);
* уменьшение h_max ровно вдвое при дроблении;
* порядки ошибки узловой Q1-интерполяции f=sin(πx)sin(πy)·e^{x/2}
  на последовательностях сеток: ‖·‖_L2 ~ h², |·|_H1 ~ h (для гладкой f
  и регулярных четырёхугольников). Критерии: порядок L2 в [1.9, 2.1],
  H1 в [0.95, 1.05] на последних уровнях равномерных и сгущённых сеток;
  на возмущённых сетках (случайный сдвиг 0.15h) — L2 в [1.8, 2.2],
  H1 в [0.9, 1.1].
Это проверки пригодности сетки для линейных элементов, не МКЭ-решателя.
"""

import numpy as np
import pytest

from src.mesh import Mesh2D, from_axes, geometric_axis, rectangle
from src.verification.mesh2d import integrate, observed_orders, q1_interpolation_errors


def f(x, y):
    return np.sin(np.pi * x) * np.sin(np.pi * y) * np.exp(0.5 * x)


def grad_f(x, y):
    e = np.exp(0.5 * x)
    fx = (np.pi * np.cos(np.pi * x) + 0.5 * np.sin(np.pi * x)) * np.sin(np.pi * y) * e
    fy = np.pi * np.sin(np.pi * x) * np.cos(np.pi * y) * e
    return fx, fy


def perturbed(mesh: Mesh2D, amplitude: float, seed: int = 0) -> Mesh2D:
    """Сдвиг внутренних узлов на случайный вектор длины ≤ amplitude·h_min."""
    rng = np.random.default_rng(seed)
    pts = mesh.points.copy()
    inner = mesh.interior_nodes()
    h = mesh.quality().h_min / np.sqrt(2)
    pts[inner] += amplitude * h * rng.uniform(-1, 1, (inner.size, 2))
    return Mesh2D(points=pts, cells=mesh.cells, cell_type=mesh.cell_type,
                  subdomain=mesh.subdomain, boundary_edges=mesh.boundary_edges,
                  boundary_marker=mesh.boundary_marker).validate()


MESHES = {
    "uniform": rectangle(2.0, 1.5, 6, 5).to_mesh(),
    "graded": from_axes(geometric_axis(0.0, 2.0, 7, 0.1),
                        geometric_axis(0.0, 1.5, 6, 5.0, symmetric=True)).to_mesh(),
    "perturbed": perturbed(rectangle(2.0, 1.5, 6, 5).to_mesh(), 0.3, seed=1),
}


@pytest.mark.parametrize("name", MESHES)
def test_geometry_of_rectangle(name):
    m = MESHES[name]
    assert m.area() == pytest.approx(3.0, rel=1e-14)
    assert m.boundary_length() == pytest.approx(7.0, rel=1e-14)
    for side, length in ((1, 2.0), (2, 1.5), (3, 2.0), (4, 1.5)):
        assert m.boundary_length(side) == pytest.approx(length, rel=1e-14)
    assert m.euler_characteristic() == 1


@pytest.mark.parametrize("name", MESHES)
@pytest.mark.parametrize("a,b", [(0, 0), (1, 0), (0, 1), (1, 1), (2, 1), (3, 0), (0, 3), (3, 3)])
def test_polynomials_integrated_exactly(name, a, b):
    m = MESHES[name]
    exact = 2.0 ** (a + 1) / (a + 1) * 1.5 ** (b + 1) / (b + 1)
    # На прямоугольниках x зависит только от ξ, y — только от η, det J постоянен:
    # степень по каждой переменной ≤ 3, достаточно n=2. На возмущённых
    # элементах x, y билинейны, det J линеен по каждой переменной: степень
    # подынтегральной функции по каждой переменной a+b+1 ≤ 2n−1.
    n = 2 if name != "perturbed" else max(2, int(np.ceil((a + b + 2) / 2)))
    assert integrate(m, lambda x, y: x**a * y**b, n) == pytest.approx(exact, rel=1e-12)


def test_h_max_halves_under_refinement():
    g = from_axes(geometric_axis(0.0, 1.0, 5, 0.2), np.linspace(0.0, 2.0, 4))
    h = []
    for _ in range(4):
        h.append(g.to_mesh().quality().h_max)
        g = g.refine()
    np.testing.assert_allclose(np.array(h[:-1]) / np.array(h[1:]), 2.0, rtol=1e-12)


def _orders(meshes):
    h, e0, e1 = [], [], []
    for m in meshes:
        a, b = q1_interpolation_errors(m, f, grad_f)
        h.append(m.quality().h_max)
        e0.append(a)
        e1.append(b)
    return observed_orders(h, e0), observed_orders(h, e1), e0


@pytest.mark.parametrize("base", [
    rectangle(1.0, 1.0, 4, 4),
    from_axes(geometric_axis(0.0, 1.0, 4, 0.25), geometric_axis(0.0, 1.0, 4, 3.0, symmetric=True)),
], ids=["uniform", "graded"])
def test_q1_interpolation_orders_on_nested_grids(base):
    grids = [base]
    for _ in range(4):
        grids.append(grids[-1].refine())
    p0, p1, e0 = _orders(g.to_mesh() for g in grids)
    assert np.all(np.diff(e0) < 0)
    assert 1.9 <= p0[-1] <= 2.1 and 1.9 <= p0[-2] <= 2.1
    assert 0.95 <= p1[-1] <= 1.05


def test_q1_interpolation_orders_on_perturbed_meshes():
    meshes = [perturbed(rectangle(1.0, 1.0, n, n).to_mesh(), 0.15, seed=n)
              for n in (8, 16, 32, 64)]
    p0, p1, _ = _orders(meshes)
    assert np.all((1.8 <= p0) & (p0 <= 2.2)), p0
    assert np.all((0.9 <= p1) & (p1 <= 1.1)), p1


def test_interpolation_error_vanishes_for_bilinear_function():
    """Q1-интерполяция точна для функций a+bx+cy+dxy на прямоугольниках."""
    m = MESHES["graded"]
    g = lambda x, y: 1.0 + 2.0 * x - 3.0 * y + 0.5 * x * y
    dg = lambda x, y: (2.0 + 0.5 * y, -3.0 + 0.5 * x)
    e0, e1 = q1_interpolation_errors(m, g, dg)
    assert e0 < 1e-13 and e1 < 1e-12
