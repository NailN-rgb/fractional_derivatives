"""Непрерывный эталон для примеров Кардашевского (2021), L=D=1.

u(x,t) = sum b_n sin(n*pi*x) E_alpha(-(n*pi)^2 t^alpha).
b_n = 2 integral_0^1 phi(x) sin(n*pi*x) dx.

Коэффициенты не зависят от сетки прямого решателя. Функция Миттаг–Леффлера
вычисляется библиотекой pymittagleffler, независимо от реализации проекта.
DOI: 10.1088/1742-6596/1715/1/012035, примеры 1–4.
"""

from functools import lru_cache
from numbers import Integral
from typing import Literal

import numpy as np
from pymittagleffler import mittag_leffler
from scipy.integrate import quad

from src.types import Array, SpaceFn

Case = Literal["smooth", "step"]
ALPHAS = (0.1, 0.3, 0.5, 0.7, 0.9)
PAPER_ESTIMATES = {
    "smooth": (0.102258, 0.303338, 0.503428, 0.702869, 0.901676),
    "step": (0.101818, 0.303081, 0.503296, 0.702825, 0.901689),
}


def initial_profile(case: Case, jump_value: float = 1.0) -> SpaceFn:
    """Профили статьи; jump_value меняет только значения в точках скачка.

    Основной эксперимент: jump_value=1 (закрытый отрезок [0.3, 0.7]).
    0 и 0.5 предназначены только для диагностики дискретизации скачка.
    Значения в двух точках не меняют непрерывные коэффициенты Фурье.
    """
    if case == "smooth":
        return lambda coords: np.exp(-((coords[0] - 0.5) ** 2))
    if case != "step":
        raise ValueError("неизвестный пример")
    if jump_value not in (0.0, 0.5, 1.0):
        raise ValueError("jump_value должен быть 0, 0.5 или 1")

    def profile(coords):
        x = np.asarray(coords[0])
        # linspace может представить 0.7 как 0.7000000000000001.
        endpoints = np.isclose(x, 0.3, rtol=0, atol=8 * np.finfo(float).eps)
        endpoints |= np.isclose(x, 0.7, rtol=0, atol=8 * np.finfo(float).eps)
        return np.where(endpoints, jump_value, ((x > 0.3) & (x < 0.7)).astype(float))

    return profile


@lru_cache(maxsize=16)
def sine_coefficients(case: Case, n_modes: int) -> Array:
    """Непрерывные коэффициенты; чётные моды нулевые по симметрии."""
    if isinstance(n_modes, bool) or not isinstance(n_modes, Integral) or n_modes < 1:
        raise ValueError("n_modes должен быть положительным целым числом")
    k = np.pi * np.arange(1, n_modes + 1)
    b = np.zeros(n_modes)
    if case == "step":
        b[::2] = 2 * (np.cos(0.3 * k[::2]) - np.cos(0.7 * k[::2])) / k[::2]
    elif case == "smooth":
        for j in range(0, n_modes, 2):
            # Квадратура с синусоидальным весом разрешает высокие частоты.
            value, error = quad(
                lambda x: np.exp(-((x - 0.5) ** 2)),
                0,
                1,
                weight="sin",
                wvar=k[j],
                epsabs=1e-13,
                epsrel=1e-13,
            )
            if error > 1e-11:
                raise ArithmeticError("недостаточная точность коэффициента Фурье")
            b[j] = 2 * value
    else:
        raise ValueError("неизвестный пример")
    b.flags.writeable = False
    return b


def reference_value(
    case: Case,
    alpha: float,
    n_modes: int = 4096,
    *,
    x: float = 0.5,
    t: float = 1.0,
) -> float:
    """Значение усечённого непрерывного ряда; точность проверяется по n_modes.

    При t=0 ряд принимает среднее односторонних пределов в точках скачка,
    а на границе — ноль. Ненулевой гладкий профиль несовместим с нулевыми
    граничными условиями в углах t=0; решение рассматривается при t>0.
    """
    if not 0 < alpha <= 1 or not np.isfinite(t) or t < 0 or not 0 <= x <= 1:
        raise ValueError("нужны 0 < alpha <= 1, t >= 0 и 0 <= x <= 1")
    b = sine_coefficients(case, n_modes)
    if x in (0.0, 1.0):
        return 0.0
    k = np.pi * np.arange(1, n_modes + 1)
    decay = np.asarray(mittag_leffler(-k * k * t**alpha, alpha, 1.0))
    if not np.all(np.isfinite(decay)) or np.max(np.abs(decay.imag)) > 1e-12:
        raise ArithmeticError("некорректное значение функции Миттаг–Леффлера")
    return float(np.sum(b * np.sin(k * x) * decay.real))
