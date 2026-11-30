from dataclasses import dataclass, replace
from math import isfinite
from numbers import Integral
from typing import Literal

import numpy as np

from src.core.discretization import Discretization
from src.core.problem import Problem
from src.forward.solver import solve
from src.protocols import Observation

from .observation import FinalPointObservation

StopReason = Literal[
    "converged", "max_iter", "small_denominator", "out_of_bounds", "stagnation"
]


@dataclass(frozen=True, slots=True)
class AlphaIteration:
    """Один выполненный прямой расчёт."""

    alpha: float
    residual: float


@dataclass(frozen=True, slots=True)
class AlphaEstimate:
    """Лучшее вычисленное приближение; bounds — допустимый диапазон поиска."""

    alpha: float
    residual: float
    n_solves: int
    bounds: tuple[float, float]
    stop_reason: StopReason
    history: tuple[AlphaIteration, ...]

    @property
    def converged(self) -> bool:
        """Достигнут допуск невязки; единственность alpha не гарантируется."""
        return self.stop_reason == "converged"


def fit(
    problem: Problem,
    disc: Discretization,
    observation: Observation,
    observed_value: float,
    alpha: float,
) -> float:
    """Невязка F(alpha) = observation(u_alpha) - observed_value.

    Каждый вызов выполняет независимый прямой расчёт неявной схемой.
    Меняется только alpha: источник, коэффициент и начальные/граничные
    условия остаются фиксированными, в том числе замыкания в функциях.
    Сетка должна описывать область [0, length] x [0, final_time].
    """
    if disc.stepper != "implicit":
        raise ValueError("для обратной задачи требуется неявная схема")
    if not isfinite(observed_value):
        raise ValueError("наблюдаемое значение должно быть конечным")
    if disc.time.n_steps < 1 or not np.allclose(
        disc.time.t[[0, -1]], [0.0, problem.final_time], rtol=1e-12, atol=0.0
    ):
        raise ValueError("временная сетка должна покрывать [0, final_time]")
    if disc.space.n_dof < 3 or not np.allclose(
        disc.space.x[[0, -1]], [0.0, problem.length], rtol=1e-12, atol=0.0
    ):
        raise ValueError("пространственная сетка должна покрывать [0, length]")

    trial_problem = replace(problem, alpha=alpha)
    value = float(observation(solve(trial_problem, disc)))
    residual = value - observed_value
    if not isfinite(residual):
        raise ValueError("расчёт наблюдения дал неконечную невязку")
    return residual


def identify_alpha(
    problem: Problem,
    disc: Discretization,
    observation: Observation,
    observed_value: float,
    alpha_start: float,
    alpha_next: float,
    *,
    bounds: tuple[float, float] = (1e-6, 1.0),
    max_iter: int = 20,
    residual_tol: float = 1e-8,
    alpha_tol: float = 1e-12,
) -> AlphaEstimate:
    """Восстановить alpha методом секущих по скалярному наблюдению.

    F(a) = observation(u_a) - observed_value;
    a_new = a1 - F(a1) * (a1 - a0) / (F(a1) - F(a0)).

    max_iter ограничивает число обновлений после двух начальных расчётов
    (всего не более max_iter + 2). Успех означает |F| <= residual_tol.
    Малый шаг, почти равные невязки и выход из bounds завершают поиск
    без успеха: недопустимые alpha не рассчитываются и не обрезаются.
    При неуспехе возвращается лучшее из вычисленных приближений.

    Нижняя граница 1e-6 — настраиваемое численное ограничение, не
    теоретический предел. alpha=1 поддерживается как классический случай.
    Все данные Problem кроме alpha фиксированы. Ошибки постановки и
    прямого расчёта передаются вызывающему коду как исключения.
    """
    lower, upper = bounds
    if not (isfinite(lower) and isfinite(upper) and 0 < lower < upper <= 1):
        raise ValueError("bounds должны удовлетворять 0 < lower < upper <= 1")
    if not (
        isfinite(alpha_start)
        and isfinite(alpha_next)
        and lower <= alpha_start <= upper
        and lower <= alpha_next <= upper
    ):
        raise ValueError("начальные alpha должны лежать внутри bounds")
    if alpha_start == alpha_next:
        raise ValueError("методу секущих нужны два различных начальных alpha")
    if isinstance(max_iter, bool) or not isinstance(max_iter, Integral) or max_iter < 0:
        raise ValueError("max_iter должен быть неотрицательным целым числом")
    if not isfinite(residual_tol) or residual_tol <= 0:
        raise ValueError("residual_tol должен быть положительным конечным числом")
    if not isfinite(alpha_tol) or alpha_tol <= 0:
        raise ValueError("alpha_tol должен быть положительным конечным числом")

    history: list[AlphaIteration] = []

    def evaluate(alpha: float) -> AlphaIteration:
        step = AlphaIteration(
            float(alpha), fit(problem, disc, observation, observed_value, float(alpha))
        )
        history.append(step)
        return step

    def finish(reason: StopReason) -> AlphaEstimate:
        best = min(history, key=lambda step: abs(step.residual))
        return AlphaEstimate(
            alpha=best.alpha,
            residual=best.residual,
            n_solves=len(history),
            bounds=(lower, upper),
            stop_reason=reason,
            history=tuple(history),
        )

    previous = evaluate(alpha_start)
    if abs(previous.residual) <= residual_tol:
        return finish("converged")
    current = evaluate(alpha_next)
    if abs(current.residual) <= residual_tol:
        return finish("converged")

    for _ in range(max_iter):
        denominator = current.residual - previous.residual
        scale = max(abs(current.residual), abs(previous.residual))
        if abs(denominator) <= 16 * np.finfo(float).eps * scale:
            return finish("small_denominator")
        candidate = current.alpha - (current.residual / denominator) * (
            current.alpha - previous.alpha
        )
        if not isfinite(candidate) or not lower <= candidate <= upper:
            return finish("out_of_bounds")
        if abs(candidate - current.alpha) <= alpha_tol:
            return finish("stagnation")
        previous, current = current, evaluate(candidate)
        if abs(current.residual) <= residual_tol:
            return finish("converged")

    return finish("max_iter")


def idetntify_alpha(
    problem: Problem,
    disc: Discretization,
    exact_sol_at_point: float,
    sxact_coord_idx: int,
    alpha_start: float,
    alpha_next: float,
    max_iter: int = 10,
    residual_tol: float = 1e-6,
) -> AlphaEstimate:
    """Совместимость с исходным именем функции и её аргументами."""
    return identify_alpha(
        problem,
        disc,
        FinalPointObservation(sxact_coord_idx),
        exact_sol_at_point,
        alpha_start,
        alpha_next,
        max_iter=max_iter,
        residual_tol=residual_tol,
    )
