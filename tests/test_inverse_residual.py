"""Модель: sin(pi*x), D=1, нулевые границы, T=0.1."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.special import erfcx

from src.core import Discretization, uniform_space, uniform_time
from src.core.problem import Problem
from src.forward.solver import solve
from src.inverce.identify import fit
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
    return problem, disc


def test_observation_uses_final_interior_value(model):
    problem, disc = model
    sol = solve(problem, disc)
    observation = FinalPointObservation(10)
    assert observation(sol) == sol.u[-1, 10]
    assert observation(sol) != sol.u[0, 10]


@pytest.mark.parametrize("index", [0, -1, 20, 21])
def test_observation_rejects_noninterior_nodes(model, index):
    problem, disc = model
    with pytest.raises(ValueError, match="внутренним"):
        FinalPointObservation(index)(solve(problem, disc))


@pytest.mark.parametrize("index", [True, 1.5])
def test_observation_rejects_noninteger_index(index):
    with pytest.raises(TypeError):
        FinalPointObservation(index)


@pytest.mark.parametrize("alpha", [0.3, 0.7, 1.0])
def test_synthetic_residual_and_repeated_calls(model, alpha):
    problem, disc = model
    observation = FinalPointObservation(10)
    data = observation(solve(replace(problem, alpha=alpha), disc))
    assert fit(problem, disc, observation, data, alpha) == pytest.approx(0, abs=1e-14)
    assert fit(problem, disc, observation, data + 0.125, alpha) == pytest.approx(-0.125)
    fit(problem, disc, observation, data, 0.5)
    assert fit(problem, disc, observation, data, alpha) == pytest.approx(0, abs=1e-14)
    assert problem.alpha == 0.7
    assert disc.memory == "auto"


def test_independent_analytic_data_converges(model):
    problem, _ = model
    # E_{1/2}(-z) = erfcx(z): независимый от решателя эталон.
    data = float(erfcx(np.pi**2 * np.sqrt(problem.final_time)))
    errors = []
    for cells, steps in [(20, 40), (40, 80), (80, 160)]:
        disc = Discretization(uniform_space(1.0, cells), uniform_time(0.1, steps))
        errors.append(
            abs(fit(problem, disc, FinalPointObservation(cells // 2), data, 0.5))
        )
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < 1e-3


@pytest.mark.parametrize("alpha", [0.0, -0.1, 1.1, np.nan, np.inf])
def test_invalid_alpha(model, alpha):
    problem, disc = model
    with pytest.raises(ValueError):
        fit(problem, disc, FinalPointObservation(10), 0.1, alpha)


@pytest.mark.parametrize("data", [np.nan, np.inf])
def test_invalid_data(model, data):
    problem, disc = model
    with pytest.raises(ValueError, match="конечным"):
        fit(problem, disc, FinalPointObservation(10), data, 0.7)


def test_requires_implicit_scheme(model):
    problem, disc = model
    with pytest.raises(ValueError, match="неявная"):
        fit(
            problem,
            replace(disc, stepper="explicit"),
            FinalPointObservation(10),
            0.1,
            0.7,
        )


def test_requires_matching_final_time(model):
    problem, disc = model
    with pytest.raises(ValueError, match="временная сетка"):
        fit(
            problem,
            replace(disc, time=uniform_time(0.2, 40)),
            FinalPointObservation(10),
            0.1,
            0.7,
        )


def test_requires_matching_domain(model):
    problem, disc = model
    with pytest.raises(ValueError, match="пространственная сетка"):
        fit(
            problem,
            replace(disc, space=uniform_space(2.0, 20)),
            FinalPointObservation(10),
            0.1,
            0.7,
        )


def test_accepts_other_scalar_observations(model):
    problem, disc = model
    assert fit(problem, disc, lambda sol: float(np.max(sol.final())), 0.0, 0.7) > 0


def test_rejects_nonfinite_calculated_observation(model):
    problem, disc = model
    with pytest.raises(ValueError, match="неконечную"):
        fit(problem, disc, lambda sol: np.nan, 0.1, 0.7)
