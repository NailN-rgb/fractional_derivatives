"""Программные и математические проверки поиска порядка по времени."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.special import erfcx

from src.core import Discretization, uniform_space, uniform_time
from src.core.problem import Problem
from src.forward.solver import solve
from src.inverce.identify import fit, identify_alpha, idetntify_alpha
from src.inverce.observation import FinalPointObservation


@pytest.fixture
def model():
    problem = Problem(
        length=1.0,
        final_time=0.1,
        alpha=0.7,
        diffusion=1.0,
        u0=lambda c: np.sin(np.pi * c[0]),
        bc_left=lambda t: 0.0,
        bc_right=lambda t: 0.0,
    )
    disc = Discretization(uniform_space(1.0, 20), uniform_time(0.1, 40))
    return problem, disc, FinalPointObservation(10)


@pytest.mark.parametrize("alpha", [0.1, 0.3, 0.5, 0.7, 0.9])
@pytest.mark.parametrize("starts", [(0.05, 0.95), (0.7, 0.95)])
def test_recovers_known_order_from_synthetic_data(model, alpha, starts):
    problem, disc, observation = model
    data = observation(solve(replace(problem, alpha=alpha), disc))
    result = identify_alpha(
        problem, disc, observation, data, *starts, residual_tol=1e-11
    )
    assert result.converged
    assert abs(result.alpha - alpha) < 1e-8
    assert abs(result.residual) <= 1e-11
    assert result.n_solves == len(result.history) <= 22
    assert all(
        result.bounds[0] <= step.alpha <= result.bounds[1] for step in result.history
    )
    assert result.residual == pytest.approx(
        fit(problem, disc, observation, data, result.alpha), abs=1e-14
    )
    assert problem.alpha == 0.7


@pytest.mark.parametrize("starts, solves", [((1.0, 0.5), 1), ((0.5, 1.0), 2)])
def test_classical_endpoint_and_early_success(model, starts, solves):
    problem, disc, observation = model
    data = observation(solve(replace(problem, alpha=1.0), disc))
    result = identify_alpha(problem, disc, observation, data, *starts)
    assert result.converged
    assert result.alpha == 1.0
    assert result.n_solves == solves


def test_analytic_observation_parameter_error_decreases(model):
    problem, _, _ = model
    # u(1/2,T) = E_{1/2}(-pi^2 sqrt(T)) = erfcx(pi^2 sqrt(T)).
    # Эталон не использует прямой решатель или реализацию Mittag-Leffler проекта.
    data = float(erfcx(np.pi**2 * np.sqrt(problem.final_time)))
    errors = []
    for cells, steps in [(20, 40), (40, 80), (80, 160)]:
        disc = Discretization(uniform_space(1.0, cells), uniform_time(0.1, steps))
        result = identify_alpha(
            problem,
            disc,
            FinalPointObservation(cells // 2),
            data,
            0.3,
            0.7,
            residual_tol=1e-11,
        )
        assert result.converged
        assert abs(result.residual) <= 1e-11
        errors.append(abs(result.alpha - 0.5))
    # При слабой особенности у t=0 не предполагаем порядок 2-alpha.
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < 0.002
    assert errors[0] > 100 * 1e-11  # малая невязка не равна точности alpha


@pytest.mark.parametrize("noise", [-1e-4, 1e-4])
def test_small_data_perturbation_matches_local_sensitivity(model, noise):
    problem, disc, observation = model
    alpha = 0.5
    data = observation(solve(replace(problem, alpha=alpha), disc))
    delta = 1e-4
    slope = (
        fit(problem, disc, observation, data, alpha + delta)
        - fit(problem, disc, observation, data, alpha - delta)
    ) / (2 * delta)
    result = identify_alpha(
        problem, disc, observation, data + noise, 0.3, 0.7, residual_tol=1e-11
    )
    assert result.converged
    assert abs(result.alpha - alpha) < 0.001
    assert result.alpha - alpha == pytest.approx(noise / slope, rel=0.02)


def test_zero_solution_cannot_fit_nonzero_data(model):
    problem, disc, observation = model
    problem = replace(problem, u0=lambda c: np.zeros_like(c[0]))
    result = identify_alpha(problem, disc, observation, 0.1, 0.3, 0.7)
    assert not result.converged
    assert result.stop_reason == "small_denominator"
    assert result.residual == -0.1
    assert result.n_solves == 2


def test_zero_residual_does_not_imply_unique_order(model):
    problem, disc, observation = model
    problem = replace(problem, u0=lambda c: np.zeros_like(c[0]))
    estimates = [
        identify_alpha(problem, disc, observation, 0.0, a, 0.9) for a in (0.2, 0.6)
    ]
    assert all(r.converged and r.residual == 0 for r in estimates)
    assert [r.alpha for r in estimates] == [0.2, 0.6]


def test_out_of_bounds_step_is_not_evaluated(model):
    problem, disc, observation = model
    data = observation(solve(replace(problem, alpha=0.9), disc))
    result = identify_alpha(problem, disc, observation, data, 0.2, 0.8)
    assert not result.converged
    assert result.stop_reason == "out_of_bounds"
    assert result.n_solves == 2
    assert result.alpha == 0.8


def test_large_step_tolerance_is_not_success(model):
    problem, disc, observation = model
    data = observation(solve(replace(problem, alpha=0.5), disc))
    result = identify_alpha(problem, disc, observation, data, 0.3, 0.7, alpha_tol=1.0)
    assert not result.converged
    assert result.stop_reason == "stagnation"
    assert result.n_solves == 2
    assert abs(result.residual) > 1e-8


@pytest.mark.parametrize("max_iter", [0, 1])
def test_iteration_limit_returns_best_evaluated_point(model, max_iter):
    problem, disc, observation = model
    data = observation(solve(replace(problem, alpha=0.5), disc))
    result = identify_alpha(
        problem, disc, observation, data, 0.3, 0.7, max_iter=max_iter
    )
    assert not result.converged
    assert result.stop_reason == "max_iter"
    assert result.n_solves == max_iter + 2
    assert abs(result.residual) == min(abs(step.residual) for step in result.history)


@pytest.mark.parametrize(
    "options",
    [
        {"bounds": (0.0, 1.0)},
        {"bounds": (0.8, 0.2)},
        {"bounds": (0.1, 1.1)},
        {"bounds": (np.nan, 1.0)},
        {"alpha_start": 0.0},
        {"alpha_next": np.inf},
        {"alpha_next": 0.3},
        {"bounds": (0.4, 0.9)},
        {"max_iter": -1},
        {"max_iter": 1.5},
        {"max_iter": True},
        {"residual_tol": 0.0},
        {"residual_tol": np.nan},
        {"alpha_tol": 0.0},
        {"alpha_tol": np.inf},
    ],
)
def test_invalid_search_parameters(model, options):
    problem, disc, observation = model
    kwargs = dict(alpha_start=0.3, alpha_next=0.7)
    kwargs.update(options)
    with pytest.raises(ValueError):
        identify_alpha(problem, disc, observation, 0.1, **kwargs)


def test_legacy_function_remains_usable(model):
    problem, disc, observation = model
    data = observation(solve(replace(problem, alpha=0.5), disc))
    result = idetntify_alpha(
        problem,
        disc,
        exact_sol_at_point=data,
        sxact_coord_idx=10,
        alpha_start=0.3,
        alpha_next=0.7,
        residual_tol=1e-11,
    )
    assert result.converged
    assert abs(result.alpha - 0.5) < 1e-8
