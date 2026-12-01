"""Оператор с потоком Капуто: программные и математические проверки.

Модель: D_t^a u = d/dx( k(x) [p D_{0+}^g u - (1-p) D_{L-}^g u] ) + f,
g = beta - 1, ненулевые условия Дирихле. Эталоны независимы от схемы:
аналитические производные Капуто полиномов (src/verification/caputo_flux.py),
численная квадратура интеграла Капуто, текущие реализации при beta = 2.
"""

from dataclasses import replace
from math import gamma

import numpy as np
import pytest
from scipy.integrate import quad

from src.core import Discretization, uniform_space, uniform_time
from src.forward.solver import solve
from src.operators.caputo_flux1d import CaputoFluxDiffusion1D, caputo_face_weights
from src.operators.laplace1d import Laplace1D
from src.operators.spectral_diffusion1d import SpectralDiffusion1D
from src.solvers.dense_lu_solver import DenseLUSolver
from src.verification.caputo_flux import CaputoFluxMMS, ROUGH_PROFILE, SMOOTH_PROFILE
from src.verification.spatial_spectral import model_problem

BETAS = [1.2, 1.5, 1.8]


def k_var(c):
    return 1.0 + 0.5 * c[0] ** 2


def max_error(mms, cells, steps=4, source=None):
    d = Discretization(uniform_space(mms.length, cells), uniform_time(mms.final_time, steps))
    p = mms.problem() if source is None else replace(mms.problem(), source=source)
    sol = solve(p, d)
    return np.abs(sol.u[-1] - mms.exact((d.space.x,), mms.final_time)).max()


def orders(errors):
    e = np.asarray(errors)
    return np.log2(e[:-1] / e[1:])


# ── веса и поток ────────────────────────────────────────────────────────────

def test_weights_limit_and_monotonicity():
    np.testing.assert_array_equal(caputo_face_weights(1.0, 6), [1, 0, 0, 0, 0, 0])
    for g in [0.2, 0.5, 0.8]:
        w = caputo_face_weights(g, 50)
        assert np.all(w > 0) and np.all(np.diff(w[1:]) < 0)
        # Сумма весов -- телескопическая: (n-1/2)^(1-g).
        assert np.isclose(w.sum(), 49.5 ** (1 - g), rtol=1e-13)


@pytest.mark.parametrize("beta", BETAS)
@pytest.mark.parametrize("skew", [0.0, 0.3, 1.0])
def test_flux_matches_independent_quadrature(beta, skew):
    """Поток кусочно-линейной функции = интеграл Капуто, взятый quad."""
    g_ord, n = beta - 1, 8
    grid = uniform_space(1.0, n)
    u = np.random.default_rng(7).normal(size=n + 1)
    slope = np.diff(u) / grid.h
    op = CaputoFluxDiffusion1D(grid, k_var, beta, skew)

    def left(xf):
        total = 0.0
        for j in range(n):
            a, b = grid.x[j], min(grid.x[j + 1], xf)
            if a >= xf:
                break
            if b < xf:
                total += slope[j] * quad(lambda s: (xf - s) ** -g_ord, a, b, limit=200)[0]
            else:   # последняя ячейка: слабая особенность (xf - s)^(-g)
                total += slope[j] * quad(lambda s: 1.0, a, b, weight="alg", wvar=(0, -g_ord))[0]
        return total / gamma(1 - g_ord)

    def right(xf):
        total = 0.0
        for j in range(n):
            a, b = max(grid.x[j], xf), grid.x[j + 1]
            if b <= xf:
                continue
            if a > xf:
                total += slope[j] * quad(lambda s: (s - xf) ** -g_ord, a, b, limit=200)[0]
            else:
                total += slope[j] * quad(lambda s: 1.0, a, b, weight="alg", wvar=(-g_ord, 0))[0]
        return -total / gamma(1 - g_ord)

    faces = (grid.x[:-1] + grid.x[1:]) / 2
    k = k_var((faces,))
    reference = np.array([k[i] * (skew * left(xf) - (1 - skew) * right(xf))
                          for i, xf in enumerate(faces)])
    np.testing.assert_allclose(op.flux(u), reference, rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("beta", BETAS + [2.0])
def test_flux_exact_for_linear_functions(beta):
    """Для линейной u интерполяция точна, поток совпадает с аналитическим."""
    mms = CaputoFluxMMS(profile=(0.7, -1.3), beta=beta, skew=0.35)
    grid = uniform_space(1.0, 16)
    op = CaputoFluxDiffusion1D(grid, lambda c: mms.k(c[0]), beta, 0.35)
    faces = (grid.x[:-1] + grid.x[1:]) / 2
    np.testing.assert_allclose(op.flux(mms.X(grid.x)), mms.flux(faces), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("beta, expected", [(1.2, 1.8), (1.5, 1.5), (1.8, 1.2)])
def test_flux_order_is_three_minus_beta(beta, expected):
    """Погрешность потока на гладком полиноме: O(h^(3-beta)), как у L1."""
    mms = CaputoFluxMMS(beta=beta)
    errs = []
    for n in [128, 256, 512, 1024]:
        grid = uniform_space(1.0, n)
        op = CaputoFluxDiffusion1D(grid, lambda c: mms.k(c[0]), beta, mms.skew)
        faces = (grid.x[:-1] + grid.x[1:]) / 2
        errs.append(np.abs(op.flux(mms.X(grid.x)) - mms.flux(faces)).max())
    assert abs(orders(errs)[-1] - expected) < 0.15


# ── алгебраические свойства ─────────────────────────────────────────────────

@pytest.mark.parametrize("beta", BETAS + [2.0])
@pytest.mark.parametrize("skew", [0.0, 0.5, 1.0])
def test_constants_in_kernel_conservation_and_stability(beta, skew):
    grid = uniform_space(1.0, 24)
    op = CaputoFluxDiffusion1D(grid, k_var, beta, skew)
    assert np.abs(op.matvec(np.ones(grid.n_dof), 0)).max() < 1e-11
    u = np.random.default_rng(3).normal(size=grid.n_dof)
    q = op.flux(u)
    # Консервативность: h * sum (G u)_i = Q_{N-1/2} - Q_{1/2}.
    assert np.isclose(grid.h * op.matvec(u, 0)[1:-1].sum(), q[-1] - q[0], rtol=1e-11, atol=1e-11)
    eig = np.linalg.eigvals(op.matrix[1:-1, 1:-1])
    assert eig.real.max() < 0


@pytest.mark.parametrize("beta", BETAS)
def test_mirror_symmetry(beta):
    """x -> L - x переставляет левую и правую производные: p -> 1 - p."""
    grid = uniform_space(1.0, 20)
    a = CaputoFluxDiffusion1D(grid, k_var, beta, 0.3).matrix
    b = CaputoFluxDiffusion1D(grid, lambda c: k_var((1.0 - c[0],)), beta, 0.7).matrix
    np.testing.assert_allclose(a, b[::-1, ::-1], rtol=1e-12, atol=1e-10)


def test_dense_solver_residual_and_boundary_rows():
    grid = uniform_space(1.0, 30)
    op = CaputoFluxDiffusion1D(grid, k_var, 1.4, 0.4)
    solver = DenseLUSolver(op)
    rhs = np.random.default_rng(5).normal(size=grid.n_dof)
    u = solver.solve(0.02, rhs, rhs, 0.0)
    residual = u - 0.02 * op.matvec(u, 0) - rhs
    assert np.abs(residual).max() < 1e-12
    assert u[0] == pytest.approx(rhs[0]) and u[-1] == pytest.approx(rhs[-1])


def test_invalid_parameters_rejected():
    grid = uniform_space(1.0, 10)
    with pytest.raises(ValueError):
        CaputoFluxDiffusion1D(grid, 1.0, 1.0)
    with pytest.raises(ValueError):
        CaputoFluxDiffusion1D(grid, 1.0, 1.5, skew=1.2)
    with pytest.raises(ValueError):
        CaputoFluxDiffusion1D(grid, lambda c: -np.ones_like(c[0]), 1.5)
    mms = CaputoFluxMMS()
    d = Discretization(uniform_space(1.0, 10), uniform_time(0.5, 5), stepper="explicit")
    with pytest.raises(ValueError):
        solve(mms.problem(), d)


# ── совпадение с текущей реализацией при beta = 2 ───────────────────────────

def test_beta2_matrix_equals_current_operators():
    grid = uniform_space(1.0, 20)
    caputo = CaputoFluxDiffusion1D(grid, k_var, 2.0, 0.3)
    spectral = SpectralDiffusion1D(grid, k_var, 2.0)
    base = (np.diag(spectral.base_diagonal) + np.diag(spectral.base_offdiagonal, 1)
            + np.diag(spectral.base_offdiagonal, -1))
    np.testing.assert_allclose(caputo.matrix[1:-1, 1:-1], -base, rtol=1e-12, atol=1e-10)
    u = np.random.default_rng(11).normal(size=grid.n_dof)    # ненулевые границы
    lap, cap = Laplace1D(grid, 2.0), CaputoFluxDiffusion1D(grid, 2.0, 2.0)
    np.testing.assert_allclose(cap.matvec(u, 0), lap.matvec(u, 0), rtol=1e-12, atol=1e-9)


@pytest.mark.parametrize("alpha", [0.6, 1.0])
def test_beta2_solution_equals_spectral_path(alpha):
    """k(x), нулевые границы: решение совпадает с SpectralDiffusion1D."""
    p = model_problem(alpha=alpha, beta=2.0)
    d = Discretization(uniform_space(1.0, 40), uniform_time(p.final_time, 40))
    ref = solve(p, d).u
    new = solve(replace(p, space_model="caputo", skew=0.25), d).u
    assert np.abs(new - ref).max() < 1e-11 * max(1.0, np.abs(ref).max())


@pytest.mark.parametrize("alpha", [0.6, 1.0])
def test_beta2_solution_equals_laplace_path_with_nonzero_bc(alpha):
    """Скалярный k, ненулевые границы: решение совпадает с Laplace1D/Thomas."""
    p = CaputoFluxMMS(beta=2.0, alpha=alpha).problem()
    p = replace(p, diffusion=1.7, source=lambda c, t: np.sin(3 * c[0]) * (1 + t),
                bc_left=lambda t: 1 + t, bc_right=lambda t: 3 - t)
    d = Discretization(uniform_space(1.0, 40), uniform_time(p.final_time, 40))
    ref = solve(replace(p, space_model="spectral"), d).u
    new = solve(p, d).u
    assert np.abs(new - ref).max() < 1e-11 * np.abs(ref).max()


# ── сходимость на точных решениях с ненулевыми границами ────────────────────

@pytest.mark.parametrize("beta", BETAS + [2.0])
@pytest.mark.parametrize("alpha, skew", [(0.6, 0.5), (1.0, 0.5), (0.6, 0.3), (1.0, 0.0)])
def test_smooth_mms_spatial_convergence(beta, alpha, skew):
    """u=(1+t)X(x), X'(0)=X'(L)=0, X(0)=1, X(L)=3; L1 по времени точна.

    Наблюдение (не доказано): при p != 1/2 порядок решения -> min(2, 3-beta),
    как у потока; при p = 1/2 главные ошибки левого и правого потоков
    частично сокращаются и порядок близок к 2. Локальная погрешность
    генератора в max-норме лишь O(h^(2-beta)) -- суперсходимость МКО.
    """
    mms = CaputoFluxMMS(beta=beta, alpha=alpha, skew=skew)
    errs = [max_error(mms, n) for n in [32, 64, 128, 256]]
    expected = 1.7 if skew == 0.5 else min(2.0, 3.0 - beta) - 0.15
    assert errs[-1] < 1e-3          # max|u| = 4.5 при t = T
    assert orders(errs)[-1] > expected


@pytest.mark.parametrize("beta", BETAS)
def test_rough_mms_order_depends_on_source_quadrature(beta):
    """X'(0) != 0: f ~ x^(-g) у границы.

    Точечный источник ограничивает порядок примерно единицей; с источником,
    усреднённым по контрольному объёму, порядок близок к 2.
    """
    mms = CaputoFluxMMS(beta=beta, profile=ROUGH_PROFILE)
    cells = [32, 64, 128, 256]
    point = [max_error(mms, n) for n in cells]
    avg = [max_error(mms, n, source=mms.cell_average_source(1.0 / n)) for n in cells]
    assert 0.9 < orders(point)[-1] < 1.15
    assert orders(avg)[-1] > 1.7


def test_nonzero_dirichlet_values_are_imposed_on_every_layer():
    mms = CaputoFluxMMS(beta=1.4, alpha=0.5)
    d = Discretization(uniform_space(1.0, 20), uniform_time(mms.final_time, 10))
    sol = solve(mms.problem(), d)
    t = d.time.t
    np.testing.assert_allclose(sol.u[:, 0], (1 + t) * 1.0, rtol=0, atol=1e-14)
    np.testing.assert_allclose(sol.u[:, -1], (1 + t) * 3.0, rtol=0, atol=1e-13)


@pytest.mark.parametrize("alpha", [0.4, 0.7])
def test_temporal_order_with_caputo_operator(alpha):
    """T(t)=1+t^2: L1 даёт O(tau^(2-alpha)); эталон -- мелкий шаг на той же сетке."""
    mms = CaputoFluxMMS(beta=1.5, alpha=alpha, time_power=2, final_time=1.0)
    grid = uniform_space(1.0, 32)
    def final(steps):
        return solve(mms.problem(), Discretization(grid, uniform_time(1.0, steps))).u[-1]
    ref = final(2048)
    errs = [np.abs(final(m) - ref).max() for m in [16, 32, 64, 128]]
    assert abs(orders(errs)[-1] - (2 - alpha)) < 0.15
