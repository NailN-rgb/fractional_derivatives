import numpy as np
import pytest
from scipy.linalg import expm

from src.core import Discretization, uniform_space, uniform_time
from src.forward.solver import solve
from src.verification.independent_l1 import dense_l1_reference, semidiscrete_reference
from src.verification.kardashevsky import ALPHAS, initial_profile, reference_value
from step_discrepancy import decompose, problem_for


@pytest.mark.parametrize("alpha", [*ALPHAS, 1.0])
def test_dense_increment_scheme_matches_all_layers(alpha):
    problem = problem_for(alpha)
    disc = Discretization(uniform_space(1.0, 50), uniform_time(1.0, 50))
    sol = solve(problem, disc)
    independent = dense_l1_reference(problem.u0(disc.space.coords), alpha, 1.0, 50)
    np.testing.assert_allclose(sol.u, independent, rtol=1e-11, atol=1e-12)
    # LAPACK решает систему вместе с граничными строками: возможны
    # погрешности округления порядка 1e-14, а не побитовое равенство нулю.
    np.testing.assert_allclose(sol.u[:, [0, -1]], 0, atol=1e-12)
    assert np.min(sol.u) >= -1e-12
    assert np.max(sol.u) <= 1 + 1e-12


def test_exact_time_reference_matches_matrix_exponential_at_alpha_one():
    # Независимая проверка нормировки DST и дискретного спектра.
    cells = 20
    grid = uniform_space(1.0, cells)
    initial = initial_profile("step")(grid.coords)
    operator = cells**2 * (
        np.diag(np.full(cells - 1, -2.0))
        + np.diag(np.ones(cells - 2), 1)
        + np.diag(np.ones(cells - 2), -1)
    )
    expected = expm(0.1 * operator) @ initial[1:-1]
    np.testing.assert_allclose(
        semidiscrete_reference(initial, 1.0, 0.1)[1:-1],
        expected,
        rtol=1e-11,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        semidiscrete_reference(initial, 0.5, 0.0), initial, atol=1e-14
    )


@pytest.mark.parametrize("alpha", ALPHAS)
def test_error_decomposition_and_independent_root_search(alpha):
    row = decompose(alpha)
    assert row["status"] == "converged"
    assert row["observation_error"] == pytest.approx(
        row["time_error"] + row["endpoint_error"] + row["remaining_space_error"],
        abs=1e-15,
    )
    assert row["endpoint_error"] > 2 * abs(row["time_error"])
    assert abs(row["remaining_space_error"]) < 2e-6
    assert row["dense_max_difference"] < 1e-12
    assert row["brent_difference"] < 1e-8
    assert row["sensitivity"] < 0
    assert row["predicted_alpha_shift"] == pytest.approx(
        row["actual_alpha_shift"], rel=0.05
    )


def test_endpoint_effect_is_linear_and_scales_with_mesh_width():
    errors = []
    for cells in (50, 100, 200):
        grid = uniform_space(1.0, cells)
        full = initial_profile("step", 1.0)(grid.coords)
        half = initial_profile("step", 0.5)(grid.coords)
        assert grid.h * np.sum(full) == pytest.approx(0.4 + grid.h)
        assert grid.h * np.sum(half) == pytest.approx(0.4)
        observed_difference = semidiscrete_reference(
            full, 0.5, 1.0
        ) - semidiscrete_reference(half, 0.5, 1.0)
        delta_solution = semidiscrete_reference(full - half, 0.5, 1.0)
        np.testing.assert_allclose(observed_difference, delta_solution, atol=1e-15)
        errors.append(observed_difference[cells // 2])
    np.testing.assert_allclose(np.array(errors[:-1]) / errors[1:], 2.0, rtol=0.01)


@pytest.mark.parametrize("jump_value", [1.0, 0.5])
def test_temporal_refinement_converges_to_semidiscrete_solution(jump_value):
    problem = problem_for(0.5, jump_value)
    space = uniform_space(1.0, 50)
    exact_time = semidiscrete_reference(problem.u0(space.coords), 0.5, 1.0)[25]
    errors = []
    for steps in (25, 50, 100, 200):
        sol = solve(problem, Discretization(space, uniform_time(1.0, steps)))
        errors.append(abs(sol.final()[25] - exact_time))
    assert errors[3] < errors[2] < errors[1] < errors[0]


def test_half_values_remove_first_order_endpoint_error():
    data = reference_value("step", 0.5)
    errors = []
    for cells in (50, 100, 200):
        grid = uniform_space(1.0, cells)
        initial = initial_profile("step", 0.5)(grid.coords)
        errors.append(abs(semidiscrete_reference(initial, 0.5, 1.0)[cells // 2] - data))
    assert errors[2] < errors[1] < errors[0]
    # Проверка наблюдаемого порядка по пространству, без временной ошибки.
    np.testing.assert_allclose(np.array(errors[:-1]) / errors[1:], 4.0, rtol=0.05)
