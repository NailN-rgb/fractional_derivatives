"""Непрерывный ряд: аналитические коэффициенты, пределы, невязка, сгущение."""

from dataclasses import replace
from math import gamma

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import erfcx

from src.core import uniform_space
from src.verification import (
    ConstantDiffusionSpectrum, QuadraticDiffusionSpectrum, SpectralReference,
    FourierReference, SeparableMMS, final_error,
)
from src.verification.mittag_leffler import mittag_leffler_vec
from src.verification.spatial_spectral import decay, mode


def polynomial_reference(spectrum, alpha=0.5, beta=1.5, n_modes=32):
    span = spectrum.transformed_length

    def profile(coords):
        x = coords[0]
        y = spectrum.transform(x)
        return y * (span - y) * spectrum.basis_weight(x)

    return SpectralReference(spectrum, alpha, beta, profile, n_modes=n_modes)


@pytest.mark.parametrize("spectrum", [ConstantDiffusionSpectrum(1.7, 2.3), QuadraticDiffusionSpectrum(1.7)])
def test_continuous_coefficients_against_polynomial_integrals(spectrum):
    ref = polynomial_reference(spectrum)
    n = np.arange(1, ref.n_modes + 1)
    span = spectrum.transformed_length
    expected = np.sqrt(2 / span) * 2 * span**3 * (1 - (-1.0)**n) / (n * np.pi)**3
    np.testing.assert_allclose(ref.coefficients, expected, atol=2e-13)
    assert np.max(ref.coefficient_errors) < 1e-11
    # Начальное условие представлено рядом, ошибка уменьшается при росте N.
    coords = (np.linspace(0, spectrum.length, 301),)
    initial_errors = [np.max(np.abs(ref.with_modes(m).exact(coords, 0) - ref.u0_fn(coords)))
                      for m in [16, 32, 64]]
    assert initial_errors[2] < initial_errors[1] < initial_errors[0]
    # |хвост| <= 8*span²/pi³ * sum_{n>N} n^-3 <= 4*span²/(pi³*N²).
    assert initial_errors[2] < 4 * span**2 / (np.pi**3 * 64**2)


@pytest.mark.parametrize("alpha", [0.1, 0.3, 0.5, 0.7, 0.9, 1.0])
@pytest.mark.parametrize("beta", [1.2, 1.5, 2.0])
def test_single_variable_coefficient_mode(alpha, beta):
    ref = SpectralReference(QuadraticDiffusionSpectrum(), alpha, beta, mode, n_modes=8)
    coords = (np.linspace(0, 1, 41),)
    t = 0.13
    if alpha in (0.5, 1.0):
        expected = decay(coords, t, alpha, beta)
    else:
        rate = (0.25 + (np.pi / np.log(2))**2) ** (beta / 2)
        expected = mode(coords) * mittag_leffler_vec(alpha, np.array([-rate * t**alpha]))[0]
    np.testing.assert_allclose(ref.exact(coords, t), expected, atol=2e-12, rtol=1e-10)
    np.testing.assert_allclose(ref.exact(coords, 0), mode(coords), atol=2e-13)
    np.testing.assert_array_equal(ref.exact((np.array([0.0, 1.0]),), t), 0)


@pytest.mark.parametrize("alpha", [0.5, 1.0])
def test_constant_coefficient_two_modes_and_classical_limits(alpha):
    length, diffusion, beta = 2.0, 3.0, 1.6
    profile = lambda c: np.sin(np.pi * c[0] / length) + 0.3 * np.sin(3 * np.pi * c[0] / length)
    ref = SpectralReference(ConstantDiffusionSpectrum(length, diffusion), alpha, beta, profile, 4)
    x = np.linspace(0, length, 37)
    t = 0.2
    for beta in [1.6, 2.0]:
        ref = replace(ref, beta=beta)
        rates = (diffusion * (np.array([1, 3]) * np.pi / length)**2)**(beta / 2)
        amplitudes = erfcx(rates * np.sqrt(t)) if alpha == 0.5 else np.exp(-rates * t)
        expected = amplitudes[0] * np.sin(np.pi*x/length) + 0.3*amplitudes[1]*np.sin(3*np.pi*x/length)
        np.testing.assert_allclose(ref.exact((x,), t), expected, atol=2e-13)


@pytest.mark.parametrize("spectrum", [ConstantDiffusionSpectrum(), QuadraticDiffusionSpectrum()])
def test_discontinuous_profile_coefficients_and_grid_independence(spectrum):
    profile = lambda c: ((c[0] > 0.3) & (c[0] < 0.7)).astype(float)
    ref = SpectralReference(spectrum, 0.5, 1.5, profile, 32, breakpoints=(0.3, 0.7))
    norm = np.sqrt(2 / spectrum.transformed_length)
    for n, coeff in enumerate(ref.coefficients[:8], 1):
        # Отдельная квадратура в исходной координате x.
        expected = quad(lambda x: norm * spectrum.basis_weight(x)
                        * np.sin(n*np.pi*spectrum.transform(x)/spectrum.transformed_length),
                        0.3, 0.7, epsabs=1e-13)[0]
        assert coeff == pytest.approx(expected, abs=2e-12)
    coords = (np.array([0.17, 0.3, 0.5, 0.7, 0.82]),)
    np.testing.assert_array_equal(ref.exact(coords, 0.1, uniform_space(1, 20)),
                                  ref.exact(coords, 0.1, uniform_space(1, 80)))
    values = [ref.with_modes(m).exact(coords, 0.1) for m in [32, 64, 128, 256]]
    differences = [np.max(np.abs(a-b)) for a, b in zip(values[:-1], values[1:])]
    assert differences[-1] < differences[0]
    assert differences[-1] < 1e-5
    assert ref.truncation_difference(coords, 0.1) == pytest.approx(differences[0])


@pytest.mark.parametrize("spectrum", [ConstantDiffusionSpectrum(), QuadraticDiffusionSpectrum()])
@pytest.mark.parametrize("alpha", [0.5, 1.0])
def test_forward_solver_converges_to_continuous_series(spectrum, alpha):
    ref = polynomial_reference(spectrum, alpha=alpha, n_modes=128)
    errors = [final_error(ref, cells, steps, 0.1) for cells, steps in [(20,40),(40,80),(80,160)]]
    assert errors[2] < errors[1] < errors[0], errors
    assert errors[-1] < 0.001, errors
    coords = (np.linspace(0, 1, 81),)
    assert ref.truncation_difference(coords, 0.1) < 1e-7


def test_fractional_equation_against_independent_power_series():
    # Независимые ряды для E_alpha и его производной Капуто.
    alpha, beta = 0.7, 1.4
    ref = SpectralReference(ConstantDiffusionSpectrum(), alpha, beta,
                            lambda c: np.sin(np.pi*c[0]), 4)
    rate = np.pi**beta
    t = (0.4 / rate)**(1/alpha)
    j = np.arange(60)
    amplitudes = np.array([(-rate)**int(m)*t**(alpha*m)/gamma(alpha*m+1) for m in j])
    caputo = sum((-rate)**int(m)*t**(alpha*(m-1))/gamma(alpha*(m-1)+1) for m in j[1:])
    value = ref.exact((np.array([0.5]),), t)[0]
    assert value == pytest.approx(amplitudes.sum(), abs=2e-13)
    assert abs(caputo + rate * value) < 2e-12


@pytest.mark.parametrize("options", [dict(alpha=0), dict(alpha=np.nan), dict(beta=1),
    dict(beta=np.inf), dict(n_modes=0), dict(n_modes=True), dict(n_modes=1.5),
    dict(quad_tol=0), dict(breakpoints=(0.7,0.3)), dict(breakpoints=(0,)),
    dict(breakpoints=(np.nan,))])
def test_invalid_parameters(options):
    args = dict(spectrum=ConstantDiffusionSpectrum(), alpha=0.5, beta=1.5,
                u0_fn=lambda c: c[0], n_modes=4)
    args.update(options)
    with pytest.raises(ValueError):
        SpectralReference(**args)


def test_invalid_evaluation_and_original_initial_profile():
    ref = polynomial_reference(QuadraticDiffusionSpectrum(), n_modes=2)
    coords = (np.array([0.4]),)
    with pytest.raises(ValueError):
        ref.exact(coords, -1)
    with pytest.raises(ValueError):
        ref.exact((np.array([1.1]),), 0)
    with pytest.raises(ValueError):
        ref.truncation_difference(coords, 0, 2)
    np.testing.assert_array_equal(ref.problem(1).u0(coords), ref.u0_fn(coords))
    assert abs(ref.exact(coords, 0)[0] - ref.problem(1).u0(coords)[0]) > 1e-5


def test_shared_reference_interface_and_legacy_fourier_calls():
    from src.viz.extract import exact as exact_field, error as error_field
    from src.forward.solver import solve
    from src.core import Discretization, uniform_time

    grid = uniform_space(1, 20)
    fourier = FourierReference(1.0, 0.5, 1.0, lambda c: np.sin(np.pi*c[0]))
    old = fourier.exact(0.1, grid)
    np.testing.assert_array_equal(old, fourier.exact(t=0.1, grid=grid))
    np.testing.assert_array_equal(old, fourier.exact(grid.coords, 0.1, grid))
    refs = [fourier, SeparableMMS(1.0, 0.5, 1.0),
            polynomial_reference(QuadraticDiffusionSpectrum())]
    for ref in refs:
        assert np.isfinite(final_error(ref, 20, 40, 0.1))
        field = exact_field(ref, grid, 0.1)
        np.testing.assert_array_equal(field.values, ref.exact(grid.coords, 0.1, grid))
        sol = solve(ref.problem(0.1, grid), Discretization(grid, uniform_time(0.1, 40)))
        error = error_field(sol, ref, 0.1)
        np.testing.assert_allclose(error.values, sol.final() - field.values)
