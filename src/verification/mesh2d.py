"""Квадратуры и Q1-интерполяция на четырёхугольных сетках для проверок сеток.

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
        raise NotImplementedError("квадратуры для треугольников будут добавлены с треугольными сетками")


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


def integrate(mesh: Mesh2D, f: Fn2, n: int = 2) -> float:
    pts, wd, _ = quadrature(mesh, n)
    return float(np.sum(wd * f(pts[..., 0], pts[..., 1])))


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
