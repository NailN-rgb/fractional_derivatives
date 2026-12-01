"""Непрерывный спектральный ряд для D_t^alpha u=-A_k^(beta/2)u.

Нулевые условия Дирихле, f=0. Коэффициенты — интегралы начального
профиля, а не DST сеточных отсчётов. Вычисление усечённого точного ряда
имеет ошибки квадратуры, функции Миттаг–Леффлера и усечения.
"""

from dataclasses import dataclass, field, replace
from numbers import Integral
from typing import Protocol
import warnings

import numpy as np
from pymittagleffler import mittag_leffler
from scipy.integrate import IntegrationWarning, quad
from scipy.special import erfcx

from ..core.grids import Grid1D
from ..core.problem import Problem
from ..types import Array, CoeffLike, Coords, SpaceFn


def _positive(value: float, name: str) -> None:
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} должен быть конечным и положительным")


class AnalyticSpectrum(Protocol):
    """Ортонормированный в L2(dx) непрерывный спектр A_k.

    Встроенные реализации используют синусный базис после замены переменной.
    """

    length: float
    diffusion: CoeffLike

    @property
    def transformed_length(self) -> float: ...
    def transform(self, x: Array) -> Array: ...
    def inverse_transform(self, y: float) -> float: ...
    def projection_weight(self, y: float) -> float: ...
    def basis_weight(self, x: Array) -> Array: ...
    def eigenvalues(self, modes: Array) -> Array: ...


@dataclass(frozen=True)
class ConstantDiffusionSpectrum:
    length: float = 1.0
    diffusion: float = 1.0

    def __post_init__(self):
        _positive(self.length, "length")
        _positive(self.diffusion, "diffusion")

    @property
    def transformed_length(self):
        return self.length

    def transform(self, x):
        return x

    def inverse_transform(self, y):
        return y

    def projection_weight(self, y):
        return 1.0

    def basis_weight(self, x):
        return np.ones_like(x)

    def eigenvalues(self, modes):
        return self.diffusion * (modes * np.pi / self.length) ** 2


@dataclass(frozen=True)
class QuadraticDiffusionSpectrum:
    """k(x)=(1+x)^2; y=log(1+x), lambda_n=1/4+(n*pi/log(1+L))^2."""

    length: float = 1.0

    def __post_init__(self):
        _positive(self.length, "length")

    @property
    def transformed_length(self):
        return np.log1p(self.length)

    def diffusion(self, coords):
        return (1 + coords[0]) ** 2

    def transform(self, x):
        return np.log1p(x)

    def inverse_transform(self, y):
        return np.expm1(y)

    def projection_weight(self, y):
        # dx=exp(y)dy, phi_n содержит exp(-y/2).
        return np.exp(y / 2)

    def basis_weight(self, x):
        return 1 / np.sqrt(1 + x)

    def eigenvalues(self, modes):
        return 0.25 + (modes * np.pi / self.transformed_length) ** 2


@dataclass(frozen=True)
class SpectralReference:
    """u=sum c_n phi_n E_alpha(-lambda_n**(beta/2)*t**alpha).

    При t=0 возвращается усечённая проекция начального профиля. В точках
    скачка полный ряд даёт среднее пределов, на границах — ноль. problem()
    сохраняет исходный профиль, чтобы его проекция не подменяла задачу.
    grid в общем интерфейсе допускается, но не влияет на эталон.
    """

    spectrum: AnalyticSpectrum
    alpha: float
    beta: float
    u0_fn: SpaceFn
    n_modes: int = 128
    breakpoints: tuple[float, ...] = ()
    quad_tol: float = 1e-11
    coefficients: Array = field(init=False, repr=False)
    coefficient_errors: Array = field(init=False, repr=False)
    _modes: Array = field(init=False, repr=False)

    def __post_init__(self):
        if not 0 < self.alpha <= 1 or not 1 < self.beta <= 2:
            raise ValueError("нужны 0 < alpha <= 1 и 1 < beta <= 2")
        if (isinstance(self.n_modes, bool) or not isinstance(self.n_modes, Integral)
                or self.n_modes < 1):
            raise ValueError("n_modes должен быть положительным целым")
        _positive(self.quad_tol, "quad_tol")
        points = np.asarray(self.breakpoints, dtype=float)
        if (points.ndim != 1 or not np.all(np.isfinite(points))
                or np.any(points <= 0) or np.any(points >= self.length)
                or np.any(np.diff(points) <= 0)):
            raise ValueError("breakpoints должны строго возрастать внутри (0, length)")
        modes = np.arange(1, self.n_modes + 1, dtype=float)
        coeffs = np.empty(self.n_modes)
        errors = np.empty(self.n_modes)
        span = self.spectrum.transformed_length
        norm = np.sqrt(2 / span)
        edges = np.r_[0.0, self.spectrum.transform(points), span]

        def envelope(y):
            x = self.spectrum.inverse_transform(y)
            value = np.asarray(self.u0_fn((np.array([x]),)), dtype=float)
            if value.size != 1 or not np.all(np.isfinite(value)):
                raise ValueError("начальный профиль должен возвращать конечные значения")
            return value.item() * self.spectrum.projection_weight(y)

        with warnings.catch_warnings():
            warnings.simplefilter("error", IntegrationWarning)
            for j, n in enumerate(modes):
                value, error = 0.0, 0.0
                for left, right in zip(edges[:-1], edges[1:]):
                    part, estimate = quad(
                        envelope, left, right, weight="sin", wvar=n * np.pi / span,
                        epsabs=self.quad_tol / (norm * (len(edges) - 1)),
                        epsrel=self.quad_tol, limit=200,
                    )
                    value += part
                    error += estimate
                coeffs[j], errors[j] = norm * value, norm * error
        if not np.all(np.isfinite(coeffs)) or not np.all(np.isfinite(errors)):
            raise ArithmeticError("неконечные коэффициенты спектрального ряда")
        for name, value in (("coefficients", coeffs), ("coefficient_errors", errors),
                            ("_modes", modes)):
            value.flags.writeable = False
            object.__setattr__(self, name, value)
        object.__setattr__(self, "breakpoints", tuple(points))

    @property
    def length(self):
        return self.spectrum.length

    @property
    def diffusion(self):
        return self.spectrum.diffusion

    def _amplitudes(self, t):
        if not np.isfinite(t) or t < 0:
            raise ValueError("t должно быть конечным и неотрицательным")
        if t == 0:
            return np.ones(self.n_modes)
        rates = self.spectrum.eigenvalues(self._modes) ** (self.beta / 2)
        z = -rates * t**self.alpha
        if not np.all(np.isfinite(z)):
            raise ValueError("спектральные аргументы вышли за диапазон конечных чисел")
        if self.alpha == 1:
            return np.exp(z)
        if self.alpha == 0.5:
            return erfcx(-z)
        result = np.asarray(mittag_leffler(z, self.alpha, 1.0))
        if not np.all(np.isfinite(result)) or np.max(np.abs(result.imag)) > 1e-12:
            raise ArithmeticError("некорректные значения функции Миттаг–Леффлера")
        return result.real

    def exact(self, coords: Coords, t: float, grid: Grid1D | None = None) -> Array:
        if len(coords) != 1:
            raise ValueError("эталон поддерживает только одну пространственную координату")
        x = np.asarray(coords[0], dtype=float)
        if not np.all(np.isfinite(x)) or np.any(x < 0) or np.any(x > self.length):
            raise ValueError("координаты должны лежать в [0, length]")
        weights = self.coefficients * self._amplitudes(t)
        y = self.spectrum.transform(x.ravel())
        basis = np.sin(np.outer(self._modes * np.pi / self.spectrum.transformed_length, y))
        values = (weights @ basis).reshape(x.shape)
        values *= np.sqrt(2 / self.spectrum.transformed_length) * self.spectrum.basis_weight(x)
        return np.where((x == 0) | (x == self.length), 0.0, values)

    def problem(self, final_time: float, grid: Grid1D | None = None) -> Problem:
        return Problem(
            length=self.length, final_time=final_time, alpha=self.alpha, beta=self.beta,
            diffusion=self.diffusion, u0=self.u0_fn,
            bc_left=lambda t: 0.0, bc_right=lambda t: 0.0,
        )

    def with_modes(self, n_modes: int):
        return replace(self, n_modes=n_modes)

    def truncation_difference(self, coords: Coords, t: float, n_modes: int | None = None) -> float:
        """max|u_M-u_N| на заданных точках; не строгая оценка остатка ряда."""
        larger = 2 * self.n_modes if n_modes is None else n_modes
        if larger <= self.n_modes:
            raise ValueError("для сравнения требуется большее число мод")
        refined = self.with_modes(larger)
        return float(np.max(np.abs(refined.exact(coords, t) - self.exact(coords, t))))
