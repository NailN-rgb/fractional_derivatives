"""Независимые эталоны для оператора с потоком Капуто.

Для полинома X(x) = sum c_m x^m на [0, L] производные Капуто порядка g
вычисляются аналитически:
    D_{0+}^g x^m      = Gamma(m+1)/Gamma(m+1-g) x^{m-g},       m >= 1,
    D_{L-}^g (L-x)^m  = Gamma(m+1)/Gamma(m+1-g) (L-x)^{m-g},   m >= 1,
производная Капуто константы равна нулю. Правая производная берётся
после разложения X по степеням s = L - x.

Искусственное решение u(x,t) = (1+t) X(x): L1-аппроксимация точна для
линейных по t функций, поэтому погрешность полностью дискретного решения
равна погрешности пространственной аппроксимации (плюс округление).
"""

from dataclasses import dataclass
from math import gamma
from typing import Callable

import numpy as np
from numpy.polynomial import Polynomial
from scipy.special import gamma as gamma_fn, rgamma

from ..core.problem import Problem
from ..types import Array

# X'(0) = X'(L) = 0, X(0) = 1, X(1) = 3: гладкое решение с ненулевыми границами.
SMOOTH_PROFILE = (1.0, 0.0, 9.0, -10.0, 3.0)  # 1 + 2x^2(3-2x) + 3x^2(1-x)^2
# X'(0) != 0: поток Капуто ~ x^{1-g}, генератор ~ x^{-g} у левой границы.
ROUGH_PROFILE = (1.0, 1.0, 0.0, 1.0)


def _power_terms(coef: Array, z: Array, order: float):
    """sum_{m>=1} c_m [Gamma(m+1)/Gamma(m+1-g) z^{m-g}] и производная по z."""
    value = np.zeros_like(z, dtype=float)
    deriv = np.zeros_like(z, dtype=float)
    with np.errstate(divide="ignore"):
        _accumulate(coef, z, order, value, deriv)
    return value, deriv


def _accumulate(coef, z, order, value, deriv) -> None:
    for m, c in enumerate(coef):
        if m == 0 or c == 0:
            continue
        g_m = gamma_fn(m + 1)
        value += c * g_m * rgamma(m + 1 - order) * z ** (m - order)
        # d/dz z^{m-g} * Gamma(m+1)/Gamma(m+1-g) = Gamma(m+1)/Gamma(m-g) z^{m-1-g}
        factor = rgamma(m - order)        # = 0 при m = 1, g = 1: производная константы
        if factor != 0:
            deriv += c * g_m * factor * z ** (m - 1 - order)


@dataclass(frozen=True)
class CaputoFluxMMS:
    """Точное решение и источник для d/dx(k [p D+ - (1-p) D-] u)."""

    profile: tuple[float, ...] = SMOOTH_PROFILE
    beta: float = 1.5
    skew: float = 0.5
    alpha: float = 0.6
    length: float = 1.0
    final_time: float = 0.5
    k: Callable[[Array], Array] = staticmethod(lambda x: 1.0 + 0.5 * x**2)
    dk: Callable[[Array], Array] = staticmethod(lambda x: x)
    time_power: int = 1      # T(t) = 1 + t^q; при q = 1 L1 по времени точна

    @property
    def order(self) -> float:
        return self.beta - 1.0

    def _poly(self) -> Polynomial:
        return Polynomial(self.profile)

    def X(self, x: Array) -> Array:
        return self._poly()(np.asarray(x, dtype=float))

    def caputo_left(self, x: Array):
        return _power_terms(np.asarray(self.profile), np.asarray(x, float), self.order)

    def caputo_right(self, x: Array):
        x = np.asarray(x, float)
        in_s = self._poly()(Polynomial([self.length, -1.0])).coef  # X(L - s)
        value, ds = _power_terms(in_s, self.length - x, self.order)
        return value, -ds                                          # d/dx = -d/ds

    def flux_profile(self, x: Array) -> Array:
        """S(x) = p D+ X - (1-p) D- X (поток без k)."""
        left, _ = self.caputo_left(x)
        right, _ = self.caputo_right(x)
        return self.skew * left - (1 - self.skew) * right

    def flux(self, x: Array) -> Array:
        return self.k(np.asarray(x, float)) * self.flux_profile(x)

    def generator_profile(self, x: Array) -> Array:
        """(k S)'(x) -- точное значение пространственного оператора на X."""
        x = np.asarray(x, float)
        left, dleft = self.caputo_left(x)
        right, dright = self.caputo_right(x)
        s = self.skew * left - (1 - self.skew) * right
        ds = self.skew * dleft - (1 - self.skew) * dright
        return self.dk(x) * s + self.k(x) * ds

    def time_factor(self, t: float) -> float:
        return 1.0 + t ** self.time_power

    def caputo_time_factor(self, t: float) -> float:
        q = self.time_power
        return gamma(q + 1) / gamma(q + 1 - self.alpha) * t ** (q - self.alpha)

    def exact(self, coords, t: float, grid=None) -> Array:
        x = coords[0] if isinstance(coords, tuple) else coords
        return self.time_factor(t) * self.X(x)

    def cell_average_source(self, h: float):
        """Источник, усреднённый по контрольному объёму [x-h/2, x+h/2].

        Для оператора усреднение точно: (Q(x+h/2) - Q(x-h/2)) / h.
        Используется, когда точечный источник сингулярен у границы.
        """
        L = self.length

        def src(coords, t):
            x = np.asarray(coords[0], float)
            xp = np.clip(x + h / 2, 1e-300, L)
            xm = np.clip(x - h / 2, 1e-300, L * (1 - 1e-15))
            avg = (self.flux(xp) - self.flux(xm)) / h
            return self.caputo_time_factor(t) * self.X(x) - self.time_factor(t) * avg
        return src

    def source(self, coords, t: float) -> Array:
        x = np.asarray(coords[0], float)
        # Граничные узлы в источник не входят; избегаем 0**(-g).
        inner = np.clip(x, 1e-300, self.length - 1e-15 * self.length)
        return (self.caputo_time_factor(t) * self.X(x)
                - self.time_factor(t) * self.generator_profile(inner))

    def problem(self) -> Problem:
        L = self.length
        return Problem(
            length=L, final_time=self.final_time, alpha=self.alpha,
            diffusion=lambda c: self.k(c[0]),
            u0=lambda c: self.X(c[0]),
            bc_left=lambda t: self.time_factor(t) * float(self.X(0.0)),
            bc_right=lambda t: self.time_factor(t) * float(self.X(L)),
            source=self.source, beta=self.beta,
            space_model="caputo", skew=self.skew,
        )
