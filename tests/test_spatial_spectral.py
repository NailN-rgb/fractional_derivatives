"""Спектральная диффузия: программные и независимые математические проверки."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.linalg import fractional_matrix_power

from src.core import Discretization, uniform_space, uniform_time
from src.forward.solver import solve
from src.operators.laplace1d import Laplace1D
from src.operators.spectral_diffusion1d import SpectralDiffusion1D
from src.solvers.spectral_solver import SpectralSolver
from src.verification.spatial_spectral import (
    coefficient, decay, eigenvalue, mode, model_problem,
)


def discretization(cells=40, steps=80, final=0.1):
    return Discretization(uniform_space(1.0, cells), uniform_time(final, steps))


@pytest.mark.parametrize("beta", [1.2, 1.5, 1.8, 2.0])
def test_independent_matrix_power_and_shift_residual(beta):
    grid = uniform_space(1.0, 12)
    op = SpectralDiffusion1D(grid, coefficient, beta)
    # Независимая сборка через матрицу дискретного градиента и потоки.
    gradient = np.diff(np.eye(grid.n_dof)[:, 1:-1], axis=0) / grid.h
    faces = (grid.x[:-1] + grid.x[1:]) / 2
    base = gradient.T @ np.diag((1 + faces)**2) @ gradient
    power = fractional_matrix_power(base, beta / 2)
    rhs = np.r_[0.0, np.random.default_rng(123).normal(size=11), 0.0]
    result = SpectralSolver(op).solve(0.03, rhs, rhs, 0.1)
    np.testing.assert_allclose(-op.matvec(rhs, 0)[1:-1], power @ rhs[1:-1], rtol=2e-12, atol=2e-10)
    residual = (np.eye(11) + 0.03 * power) @ result[1:-1] - rhs[1:-1]
    assert np.linalg.norm(residual, np.inf) < 1e-11
    assert np.array_equal(result[[0, -1]], [0, 0])


@pytest.mark.parametrize("alpha", [0.5, 1.0])
def test_beta_two_matches_existing_solver(alpha):
    p = replace(model_problem(alpha=alpha, beta=2), diffusion=2.3)
    disc = discretization()
    old = solve(p, disc).u
    new = solve(replace(p, diffusion=lambda c: 2.3), disc).u
    np.testing.assert_allclose(new, old, rtol=2e-11, atol=2e-12)
    grid = disc.space
    op = SpectralDiffusion1D(grid, 2.3, 2)
    np.testing.assert_allclose(op.matvec(mode(grid.coords), 0),
                               Laplace1D(grid, 2.3).matvec(mode(grid.coords), 0), atol=2e-10)


@pytest.mark.parametrize("beta", [1.2, 1.5, 1.8, 2.0])
def test_constant_coefficient_normalization(beta):
    grid = uniform_space(1.0, 40)
    op = SpectralDiffusion1D(grid, 3.0, beta)
    phi = np.sin(np.pi * grid.x)
    phi[[0, -1]] = 0
    rate = (3 * 4 / grid.h**2 * np.sin(np.pi / 80)**2) ** (beta / 2)
    np.testing.assert_allclose(op.matvec(phi, 0), -rate * phi, atol=2e-10)


@pytest.mark.parametrize("beta", [1.2, 1.5, 1.8, 2.0])
def test_variable_coefficient_continuous_eigenmode_convergence(beta):
    # Пространственная ошибка отдельно от временной; взвешенная L2-норма.
    errors = []
    for cells in [20, 40, 80]:
        grid = uniform_space(1.0, cells)
        op = SpectralDiffusion1D(grid, coefficient, beta)
        phi = mode(grid.coords)
        residual = op.matvec(phi, 0) + eigenvalue() ** (beta / 2) * phi
        errors.append(np.sqrt(grid.h) * np.linalg.norm(residual))
    rates = np.log2(np.array(errors[:-1]) / errors[1:])
    assert np.all(rates > 1.8), (errors, rates)
    assert errors[-1] < 0.003


@pytest.mark.parametrize("alpha", [0.5, 1.0])
@pytest.mark.parametrize("beta", [1.2, 1.5, 1.8, 2.0])
def test_independent_variable_coefficient_decay_refinement(alpha, beta):
    errors = []
    p = model_problem(alpha, beta)
    for cells, steps in [(20, 40), (40, 80), (80, 160)]:
        disc = discretization(cells, steps)
        sol = solve(p, disc)
        exact = decay(disc.space.coords, p.final_time, alpha, beta)
        errors.append(np.max(np.abs(sol.final() - exact)))
        np.testing.assert_array_equal(sol.u[:, [0, -1]], 0)
        np.testing.assert_array_equal(sol.u[0], mode(disc.space.coords))
        # Энергия для однородной задачи; контроль положительности данной модели.
        assert np.max(np.diff(np.linalg.norm(sol.u, axis=1))) < 1e-12
        assert np.min(sol.u) > -1e-12
    assert errors[2] < errors[1] < errors[0], errors
    assert errors[-1] < 0.003, errors


@pytest.mark.parametrize("alpha,minimum_rate", [(0.5, 1.35), (1.0, 0.9)])
def test_smooth_manufactured_time_convergence(alpha, minimum_rate):
    # u=t**2*phi, T=1; аналитический источник, без особенности при t=0.
    p = model_problem(alpha, 1.5, final_time=1.0, manufactured=True)
    errors = []
    for steps in [10, 20, 40]:
        disc = discretization(320, steps, final=1.0)
        sol = solve(p, disc)
        errors.append(np.max(np.abs(sol.final() - mode(disc.space.coords))))
    rates = np.log2(np.array(errors[:-1]) / errors[1:])
    assert np.all(rates > minimum_rate), (errors, rates)
    assert errors[-1] < 0.003


@pytest.mark.parametrize("beta", [1, 0, 2.1, np.nan, np.inf])
def test_invalid_beta(beta):
    with pytest.raises(ValueError, match="beta"):
        model_problem(beta=beta)


@pytest.mark.parametrize("k", [0, -1, np.nan, np.inf,
                                  lambda c: -np.ones_like(c[0]),
                                  lambda c: np.full_like(c[0], np.nan),
                                  lambda c: np.ones(3)])
def test_invalid_coefficient(k):
    with pytest.raises(ValueError, match="коэффициент"):
        solve(replace(model_problem(), diffusion=k), discretization())


@pytest.mark.parametrize("boundary", [lambda t: 1, lambda t: t, lambda t: np.nan])
def test_nonzero_or_invalid_boundary_rejected(boundary):
    with pytest.raises(ValueError, match="нулевые"):
        solve(replace(model_problem(), bc_left=boundary), discretization())


def test_explicit_rejected_and_no_interior_grid_rejected():
    with pytest.raises(ValueError, match="неявная"):
        solve(model_problem(), replace(discretization(), stepper="explicit"))
    with pytest.raises(ValueError, match="внутренние"):
        solve(model_problem(), discretization(cells=1))


def test_smallest_grid_and_repeated_solves():
    disc = discretization(cells=2)
    a = solve(model_problem(), disc).u
    b = solve(model_problem(), disc).u
    np.testing.assert_array_equal(a, b)
    assert np.all(np.isfinite(a))


@pytest.mark.parametrize("alpha", [0.5, 1.0])
def test_two_continuous_modes_and_inverse_alpha_compatibility(alpha):
    from src.inverce.identify import identify_alpha
    from src.inverce.observation import FinalPointObservation

    p = replace(model_problem(alpha, 1.5),
                u0=lambda c: mode(c) + 0.2 * mode(c, 2))
    disc = discretization(80, 160)
    sol = solve(p, disc)
    exact = (decay(disc.space.coords, 0.1, alpha, 1.5)
             + 0.2 * decay(disc.space.coords, 0.1, alpha, 1.5, 2))
    assert np.max(np.abs(sol.final() - exact)) < 0.003
    if alpha == 0.5:
        # Только проверка поиска: данные получены тем же дискретным решателем.
        obs = FinalPointObservation(40)
        result = identify_alpha(p, disc, obs, obs(sol), 0.4, 0.6, residual_tol=1e-11)
        assert result.converged
        assert abs(result.alpha - alpha) < 1e-8
