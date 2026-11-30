"""Проверки эталона и восстановления для двух начальных условий статьи."""

import numpy as np
import pytest
from pymittagleffler import mittag_leffler
from scipy.integrate import quad
from scipy.special import erfcx

from src.core import Discretization, uniform_space, uniform_time
from src.core.problem import Problem
from src.inverce.identify import identify_alpha
from src.inverce.observation import FinalPointObservation
from src.verification.kardashevsky import (
    ALPHAS,
    initial_profile,
    reference_value,
    sine_coefficients,
)
from src.verification.mittag_leffler import mittag_leffler_vec


@pytest.mark.parametrize("case", ["smooth", "step"])
def test_coefficients_against_independent_quadrature(case):
    profile = initial_profile(case)
    coefficients = sine_coefficients(case, 9)
    for n, coefficient in enumerate(coefficients, start=1):
        value = (
            2
            * quad(
                lambda x: float(profile((np.array(x),))) * np.sin(n * np.pi * x),
                0,
                1,
                points=[0.3, 0.7],
                epsabs=1e-12,
            )[0]
        )
        assert coefficient == pytest.approx(value, abs=1e-12)
    assert np.all(coefficients[1::2] == 0)


@pytest.mark.parametrize("alpha", ALPHAS)
def test_independent_mittag_leffler_implementations_agree(alpha):
    # Покрывает интегральную и асимптотическую ветви реализации проекта.
    z = -(np.pi**2) * np.array([1, 3, 5, 10, 100, 4096], dtype=float) ** 2
    independent = np.asarray(mittag_leffler(z, alpha, 1.0))
    np.testing.assert_allclose(independent.imag, 0, atol=1e-14)
    np.testing.assert_allclose(
        independent.real, mittag_leffler_vec(alpha, z), rtol=1e-10, atol=1e-14
    )


@pytest.mark.parametrize("alpha", [0.5, 1.0])
def test_mittag_leffler_special_cases(alpha):
    z = -(np.pi**2) * np.arange(1, 20, dtype=float) ** 2
    expected = erfcx(-z) if alpha == 0.5 else np.exp(z)
    np.testing.assert_allclose(
        mittag_leffler(z, alpha, 1.0).real, expected, rtol=1e-12, atol=1e-15
    )


@pytest.mark.parametrize("case", ["smooth", "step"])
@pytest.mark.parametrize("alpha", ALPHAS)
def test_reference_stabilizes_as_mode_count_increases(case, alpha):
    values = [reference_value(case, alpha, m) for m in (512, 1024, 2048, 4096)]
    assert abs(values[-1] - values[0]) < 1e-9
    assert abs(values[-1] - values[-2]) < 1e-11
    assert abs(values[-1] - values[-2]) < abs(values[1] - values[0])


@pytest.mark.parametrize("case", ["smooth", "step"])
def test_reference_boundary_symmetry_and_classical_decay(case):
    assert reference_value(case, 0.5, x=0) == 0
    assert reference_value(case, 0.5, x=1) == 0
    assert reference_value(case, 0.5, x=0.2) == pytest.approx(
        reference_value(case, 0.5, x=0.8), abs=1e-13
    )
    # При alpha=1, T=1 вклад мод n>=3 меньше 1e-38.
    expected = sine_coefficients(case, 1)[0] * np.exp(-(np.pi**2))
    assert reference_value(case, 1.0) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("cells", [50, 100, 200])
@pytest.mark.parametrize("jump_value", [0.0, 0.5, 1.0])
def test_jump_convention_is_symmetric_and_explicit(cells, jump_value):
    grid = uniform_space(1.0, cells)
    values = initial_profile("step", jump_value)(grid.coords)
    assert values[3 * cells // 10] == values[7 * cells // 10] == jump_value
    np.testing.assert_array_equal(values, values[::-1])
    assert values[cells // 2] == 1


@pytest.mark.parametrize("case", ["smooth", "step"])
@pytest.mark.parametrize("alpha", ALPHAS)
def test_inverse_error_decreases_on_refined_grids(case, alpha):
    data = reference_value(case, alpha)
    problem = Problem(
        1.0, 1.0, alpha, 1.0, initial_profile(case), lambda t: 0.0, lambda t: 0.0
    )
    errors = []
    for cells in (50, 100, 200):
        disc = Discretization(uniform_space(1.0, cells), uniform_time(1.0, cells))
        result = identify_alpha(
            problem,
            disc,
            FinalPointObservation(cells // 2),
            data,
            0.05,
            0.95,
            max_iter=30,
            residual_tol=1e-11,
        )
        assert result.converged
        assert abs(result.residual) <= 1e-11
        errors.append(abs(result.alpha - alpha))
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < 0.02
    # Наблюдаемый регрессионный критерий, а не теоретическая оценка порядка.
    assert errors[2] / errors[0] < 0.3


@pytest.mark.parametrize("case", ["smooth", "step"])
@pytest.mark.parametrize("alpha", ALPHAS)
def test_different_initial_guesses_recover_same_discrete_root(case, alpha):
    problem = Problem(
        1.0, 1.0, alpha, 1.0, initial_profile(case), lambda t: 0.0, lambda t: 0.0
    )
    disc = Discretization(uniform_space(1.0, 50), uniform_time(1.0, 50))
    data = reference_value(case, alpha)
    estimates = []
    for starts in ((0.05, 0.95), (0.95, 0.05), (0.2, 0.8), (0.8, 0.2)):
        result = identify_alpha(
            problem,
            disc,
            FinalPointObservation(25),
            data,
            *starts,
            max_iter=30,
            residual_tol=1e-11,
        )
        assert result.converged
        estimates.append(result.alpha)
    assert max(estimates) - min(estimates) < 1e-8
