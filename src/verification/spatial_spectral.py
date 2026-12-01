"""Независимый непрерывный эталон: k(x)=(1+x)^2 на [0,1].

При y=log(1+x), phi=exp(-y/2) sin(m*pi*y/log(2)):
-d/dx((1+x)^2 phi') = lambda*phi, lambda=1/4+(m*pi/log(2))^2.
Следовательно A_k**(beta/2) phi = lambda**(beta/2) phi.
Сеточная матрица при вычислении эталона не используется.
"""

import numpy as np
from scipy.special import erfcx, gamma

from ..core.problem import Problem


def coefficient(coords):
    return (1 + coords[0]) ** 2


def mode(coords, number=1):
    x = coords[0]
    values = np.sin(number * np.pi * np.log1p(x) / np.log(2)) / np.sqrt(1 + x)
    return np.where((x == 0) | (x == 1), 0.0, values)


def eigenvalue(number=1):
    return 0.25 + (number * np.pi / np.log(2)) ** 2


def decay(coords, t, alpha, beta, number=1):
    rate = eigenvalue(number) ** (beta / 2)
    if alpha == 1:
        amplitude = np.exp(-rate * t)
    elif alpha == 0.5:
        amplitude = erfcx(rate * np.sqrt(t))
    else:
        raise ValueError("независимый эталон decay поддерживает alpha=0.5 или 1")
    return amplitude * mode(coords, number)


def model_problem(alpha=1.0, beta=1.5, final_time=0.1, manufactured=False):
    """Без источника: ML-затухание; manufactured: точное u=t**2*phi."""
    rate = eigenvalue() ** (beta / 2)

    def source(coords, t):
        return (2 * t ** (2 - alpha) / gamma(3 - alpha) + rate * t**2) * mode(coords)

    return Problem(
        length=1.0, final_time=final_time, alpha=alpha, beta=beta,
        diffusion=coefficient,
        u0=(lambda c: np.zeros_like(c[0])) if manufactured else mode,
        bc_left=lambda t: 0.0, bc_right=lambda t: 0.0,
        source=source if manufactured else None,
    )
