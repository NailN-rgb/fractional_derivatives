"""Независимые проверки 1D L1-схемы: постоянный D, нулевые границы, f=0.

Только для небольших проверочных расчётов, не замена модульному решателю.
Не используются его сборщик, веса, модель памяти или решатель системы.
"""

import numpy as np
from pymittagleffler import mittag_leffler
from scipy.fft import dst, idst
from scipy.special import gamma


def dense_l1_reference(
    initial, alpha, final_time, n_steps, *, length=1.0, diffusion=1.0
):
    """L1 через свёртку приращений и независимое плотное решение системы.

    mu * sum_{j=0}^{n-1} b_j (u^{n-j} - u^{n-j-1}) = A_h u^n,
    b_j = (j+1)^(1-alpha) - j^(1-alpha), b_0=1.
    Возвращает все слои, включая нулевые граничные узлы.
    """
    initial = np.asarray(initial, dtype=float)
    if initial.ndim != 1 or initial.size < 3 or np.any(initial[[0, -1]] != 0):
        raise ValueError("нужен одномерный профиль с нулевыми границами")
    if (
        not 0 < alpha <= 1
        or final_time <= 0
        or n_steps < 1
        or length <= 0
        or diffusion <= 0
    ):
        raise ValueError("некорректные параметры модельной задачи")
    size = initial.size - 2
    h = length / (initial.size - 1)
    operator = (
        diffusion
        / h**2
        * (
            np.diag(np.full(size, -2.0))
            + np.diag(np.ones(size - 1), 1)
            + np.diag(np.ones(size - 1), -1)
        )
    )
    mu = (final_time / n_steps) ** (-alpha) / gamma(2 - alpha)
    matrix = mu * np.eye(size) - operator
    result = np.zeros((n_steps + 1, initial.size))
    result[0] = initial
    for n in range(1, n_steps + 1):
        history = np.zeros(size)
        for j in range(1, n):
            weight = (j + 1) ** (1 - alpha) - j ** (1 - alpha)
            history += weight * (result[n - j, 1:-1] - result[n - j - 1, 1:-1])
        result[n, 1:-1] = np.linalg.solve(matrix, mu * (result[n - 1, 1:-1] - history))
    return result


def semidiscrete_reference(initial, alpha, t, *, length=1.0, diffusion=1.0):
    """Точное по времени решение D_t^alpha u_h=A_h u_h через спектр A_h.

    В отличие от L1, временного шага нет. Пространственный центральный
    разностный оператор сохранён: lambda_k=-4D/h^2 sin^2(k*pi/(2N)).
    """
    initial = np.asarray(initial, dtype=float)
    if initial.ndim != 1 or initial.size < 3 or np.any(initial[[0, -1]] != 0):
        raise ValueError("нужен одномерный профиль с нулевыми границами")
    if not 0 < alpha <= 1 or t < 0 or length <= 0 or diffusion <= 0:
        raise ValueError("некорректные параметры модельной задачи")
    cells = initial.size - 1
    h = length / cells
    eigenvalues = (
        -4 * diffusion / h**2 * np.sin(np.arange(1, cells) * np.pi / (2 * cells)) ** 2
    )
    coefficients = dst(initial[1:-1], type=1, norm="ortho")
    decay = np.asarray(mittag_leffler(eigenvalues * t**alpha, alpha, 1.0))
    if not np.all(np.isfinite(decay)) or np.max(np.abs(decay.imag)) > 1e-12:
        raise ArithmeticError("некорректная функция Миттаг–Леффлера")
    result = np.zeros_like(initial)
    result[1:-1] = idst(coefficients * decay.real, type=1, norm="ortho")
    return result
