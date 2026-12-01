"""Квадратуры и узловая интерполяция (Q1, P1) на сетках для проверок сеток.

Треугольники: формулы в барицентрических координатах, точные для
многочленов степени ``degree`` ∈ {1, 2, 5}: центр тяжести; три точки
(1/6, 1/6, 2/3); семиточечная формула степени 5 (Радон, в записи Dunavant
1985) с весами 9/40 и (155 ∓ √15)/1200, точки a=(6 ∓ √15)/21.
Отображение на треугольник аффинно, поэтому формула точна для многочленов
от (x, y) той же степени. P1-интерполянт линеен, его градиент постоянен.

Четырёхугольники:

Элемент — образ квадрата [-1, 1]² при билинейном отображении
x(ξ, η) = Σ_a N_a(ξ, η) x_a, N_a — билинейные функции Лагранжа, вершины
перечислены против часовой стрелки: (−1,−1), (1,−1), (1,1), (−1,1).
Интегралы вычисляются тензорной формулой Гаусса–Лежандра с n×n узлами
и весом |det J|. Для билинейных элементов произведение многочлена степени
p на det J имеет по каждой переменной степень не выше p+1, поэтому формула
с n узлами точна для многочленов степени p ≤ 2n−2 (для прямоугольников и
параллелограммов, где det J постоянен, — для p ≤ 2n−1 по каждой переменной).

Модуль служит для математической проверки сеток, а не является МКЭ-решателем.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..mesh.mesh2d import Mesh2D
from ..types import Array

Fn2 = Callable[[Array, Array], Array]

_REF = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])


def _reference_rule(n: int) -> tuple[Array, Array, Array, Array]:
    g, w = np.polynomial.legendre.leggauss(n)
    xi, eta = np.meshgrid(g, g, indexing="xy")
    xi, eta = xi.ravel(), eta.ravel()
    weights = np.outer(w, w).ravel()
    sx, sy = _REF[:, 0], _REF[:, 1]
    N = 0.25 * (1 + np.outer(xi, sx)) * (1 + np.outer(eta, sy))          # (q, 4)
    dN_dxi = 0.25 * sx[None, :] * (1 + np.outer(eta, sy))
    dN_deta = 0.25 * sy[None, :] * (1 + np.outer(xi, sx))
    return N, dN_dxi, dN_deta, weights


def _require_quad(mesh: Mesh2D) -> None:
    if mesh.cell_type != "quad":
        raise ValueError("ожидается четырёхугольная сетка")


def _triangle_rule(degree: int) -> tuple[Array, Array]:
    """Барицентрические координаты (q, 3) и веса (сумма 1)."""
    if degree == 1:
        return np.full((1, 3), 1.0 / 3.0), np.ones(1)
    if degree == 2:
        lam = np.array([[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]])
        return lam, np.full(3, 1.0 / 3.0)
    if degree == 5:
        r = np.sqrt(15.0)
        rows, weights = [[1 / 3, 1 / 3, 1 / 3]], [9 / 40]
        for a, w in (((6 - r) / 21, (155 - r) / 1200), ((6 + r) / 21, (155 + r) / 1200)):
            b = 1 - 2 * a
            rows += [[b, a, a], [a, b, a], [a, a, b]]
            weights += [w] * 3
        return np.array(rows), np.array(weights)
    raise ValueError("для треугольников доступны степени точности 1, 2, 5")


def triangle_quadrature(mesh: Mesh2D, degree: int = 5) -> tuple[Array, Array]:
    """Узлы (NT, q, 2) и веса с площадью (NT, q) для треугольной сетки."""
    if mesh.cell_type != "triangle":
        raise ValueError("ожидается треугольная сетка")
    lam, w = _triangle_rule(degree)
    xy = mesh.points[mesh.cells]                                      # (NT, 3, 2)
    pts = np.einsum("qa,ead->eqd", lam, xy)
    area = mesh.signed_cell_areas()
    if np.any(area <= 0):
        raise ValueError("треугольник вырожден или ориентирован по часовой стрелке")
    return pts, area[:, None] * w[None, :]


def p1_gradients(mesh: Mesh2D) -> Array:
    """Градиенты базисных функций P1 на элементах, форма (NT, 3, 2).

    ∇φ_i = (−(y_k − y_j), x_k − x_j)/(2|e|) для ребра (j, k), противолежащего
    вершине i (как функция grad в п. 1.7.5 пособия Даутова).
    """
    xy = mesh.points[mesh.cells]
    opp = np.roll(xy, -2, axis=1) - np.roll(xy, -1, axis=1)          # x_k − x_j
    area2 = 2.0 * mesh.signed_cell_areas()[:, None]
    return np.stack([-opp[..., 1] / area2, opp[..., 0] / area2], axis=-1)


def quadrature(mesh: Mesh2D, n: int = 2) -> tuple[Array, Array, Array]:
    """Узлы (NT, q, 2), веса с |det J| (NT, q) и обратные якобианы (NT, q, 2, 2)."""
    _require_quad(mesh)
    N, dxi, deta, w = _reference_rule(n)
    xy = mesh.points[mesh.cells]                                      # (NT, 4, 2)
    pts = np.einsum("qa,ead->eqd", N, xy)
    J = np.stack([np.einsum("qa,ead->eqd", dxi, xy),
                  np.einsum("qa,ead->eqd", deta, xy)], axis=-2)        # J[e,q,r,d]=∂x_d/∂ξ_r
    det = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]
    if np.any(det <= 0):
        raise ValueError("det J ≤ 0: элемент вырожден или ориентирован по часовой стрелке")
    return pts, w[None, :] * det, np.linalg.inv(J)


def integrate(mesh: Mesh2D, f: Fn2, n: int = 2, *, degree: int = 5) -> float:
    """Интеграл f по сетке: Гаусс n×n на четырёхугольниках,
    формула степени ``degree`` на треугольниках."""
    if mesh.cell_type == "triangle":
        pts, wd = triangle_quadrature(mesh, degree)
    else:
        pts, wd, _ = quadrature(mesh, n)
    return float(np.sum(wd * f(pts[..., 0], pts[..., 1])))


def interpolation_errors(mesh: Mesh2D, f: Fn2,
                         grad_f: Callable[[Array, Array], tuple[Array, Array]]) -> tuple[float, float]:
    """Ошибки узловой интерполяции (P1 или Q1): (‖f − I_h f‖_L2, |f − I_h f|_H1)."""
    if mesh.cell_type == "quad":
        return q1_interpolation_errors(mesh, f, grad_f)
    lam, _ = _triangle_rule(5)
    pts, wd = triangle_quadrature(mesh, 5)
    x, y = mesh.coords
    u = f(x, y)[mesh.cells]                                           # (NT, 3)
    uh = u @ lam.T
    grad_h = np.einsum("ea,ead->ed", u, p1_gradients(mesh))[:, None, :]
    fx, fy = grad_f(pts[..., 0], pts[..., 1])
    e0 = f(pts[..., 0], pts[..., 1]) - uh
    e1 = (fx - grad_h[..., 0]) ** 2 + (fy - grad_h[..., 1]) ** 2
    return float(np.sqrt(np.sum(wd * e0**2))), float(np.sqrt(np.sum(wd * e1)))


def q1_interpolation_errors(mesh: Mesh2D, f: Fn2, grad_f: Callable[[Array, Array], tuple[Array, Array]],
                            n: int = 4) -> tuple[float, float]:
    """Ошибки узловой Q1-интерполяции: (‖f − I_h f‖_L2, |f − I_h f|_H1)."""
    _require_quad(mesh)
    N, dxi, deta, _ = _reference_rule(n)
    pts, wd, Jinv = quadrature(mesh, n)
    x, y = mesh.coords
    u = f(x, y)[mesh.cells]                                           # (NT, 4)
    uh = u @ N.T                                                      # (NT, q)
    d_ref = np.stack([u @ dxi.T, u @ deta.T], axis=-1)                # (NT, q, 2) по ξ, η
    # ∇_x u = J^{-T} ∇_ξ u, где J[r, d] = ∂x_d/∂ξ_r, т.е. ∇_x = Jinv · ∇_ξ.
    grad_h = np.einsum("eqdr,eqr->eqd", Jinv, d_ref)
    fx, fy = grad_f(pts[..., 0], pts[..., 1])
    e0 = f(pts[..., 0], pts[..., 1]) - uh
    e1 = (fx - grad_h[..., 0]) ** 2 + (fy - grad_h[..., 1]) ** 2
    return float(np.sqrt(np.sum(wd * e0**2))), float(np.sqrt(np.sum(wd * e1)))


def observed_orders(h: Array, err: Array) -> Array:
    """Наблюдаемые порядки log(e_k/e_{k+1}) / log(h_k/h_{k+1})."""
    h, err = np.asarray(h), np.asarray(err)
    return np.log(err[:-1] / err[1:]) / np.log(h[:-1] / h[1:])
