"""Разложение ошибки наблюдения для ступеньки; независимые проверки решателя.

Запуск: OPENBLAS_NUM_THREADS=1 .venv/bin/python step_discrepancy.py
Сохраняет отдельные CSV в inverse_results/step_discrepancy/.
"""

import csv
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from src.core import Discretization, uniform_space, uniform_time
from src.core.problem import Problem
from src.forward.solver import solve
from src.inverce.identify import fit, identify_alpha
from src.inverce.observation import FinalPointObservation
from src.verification.independent_l1 import dense_l1_reference, semidiscrete_reference
from src.verification.kardashevsky import ALPHAS, initial_profile, reference_value


def problem_for(alpha, jump_value=1.0):
    return Problem(
        1.0,
        1.0,
        alpha,
        1.0,
        initial_profile("step", jump_value),
        lambda t: 0.0,
        lambda t: 0.0,
    )


def decompose(alpha, cells=50, steps=50):
    problem = problem_for(alpha)
    disc = Discretization(uniform_space(1.0, cells), uniform_time(1.0, steps))
    observation = FinalPointObservation(cells // 2)
    initial = problem.u0(disc.space.coords)
    half_initial = initial_profile("step", 0.5)(disc.space.coords)
    sol = solve(problem, disc)
    dense = dense_l1_reference(initial, alpha, 1.0, steps)
    full_exact_time = semidiscrete_reference(initial, alpha, 1.0)[cells // 2]
    half_exact_time = semidiscrete_reference(half_initial, alpha, 1.0)[cells // 2]
    data = reference_value("step", alpha)
    calculated = observation(sol)
    delta = 1e-4
    slope = (
        fit(problem, disc, observation, 0.0, alpha + delta)
        - fit(problem, disc, observation, 0.0, alpha - delta)
    ) / (2 * delta)
    estimate = identify_alpha(
        problem, disc, observation, data, 0.05, 0.95, residual_tol=1e-11
    )
    brent = brentq(
        lambda a: fit(problem, disc, observation, data, a), 0.05, 0.95, xtol=1e-13
    )
    return dict(
        alpha=alpha,
        cells=cells,
        steps=steps,
        exact_observation=data,
        computed_observation=calculated,
        observation_error=calculated - data,
        time_error=calculated - full_exact_time,
        endpoint_error=full_exact_time - half_exact_time,
        remaining_space_error=half_exact_time - data,
        dense_max_difference=float(np.max(np.abs(sol.u - dense))),
        sensitivity=slope,
        predicted_alpha_shift=-(calculated - data) / slope,
        recovered_alpha=estimate.alpha,
        status=estimate.stop_reason,
        actual_alpha_shift=estimate.alpha - alpha,
        brent_alpha=brent,
        brent_difference=abs(brent - estimate.alpha),
    )


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    output = Path(__file__).resolve().parent / "inverse_results" / "step_discrepancy"
    output.mkdir(parents=True, exist_ok=True)
    rows = [decompose(alpha) for alpha in ALPHAS]
    write_csv(output / "decomposition.csv", rows)
    for row in rows:
        print(row)

    # Временная сетка сгущается при фиксированном пространственном профиле.
    # Сравниваем с пределом tau -> 0, не предполагая, что он равен alpha_true.
    data = reference_value("step", 0.5)
    temporal_rows, spatial_rows = [], []
    for jump_value in (1.0, 0.5):
        problem = problem_for(0.5, jump_value)
        space = uniform_space(1.0, 50)
        initial = problem.u0(space.coords)
        limit = brentq(
            lambda a: semidiscrete_reference(initial, a, 1.0)[25] - data,
            0.05,
            0.95,
            xtol=1e-13,
        )
        for steps in (25, 50, 100, 200, 400):
            disc = Discretization(space, uniform_time(1.0, steps))
            estimate = identify_alpha(
                problem,
                disc,
                FinalPointObservation(25),
                data,
                0.05,
                0.95,
                residual_tol=1e-11,
            )
            temporal_rows.append(
                dict(
                    alpha_true=0.5,
                    cells=50,
                    steps=steps,
                    jump_value=jump_value,
                    alpha_found=estimate.alpha,
                    exact_time_alpha=limit,
                    alpha_error=abs(estimate.alpha - 0.5),
                    status=estimate.stop_reason,
                )
            )
        for cells in (50, 100, 200, 400):
            grid = uniform_space(1.0, cells)
            initial = problem.u0(grid.coords)
            observation = semidiscrete_reference(initial, 0.5, 1.0)[cells // 2]
            estimate = brentq(
                lambda a: semidiscrete_reference(initial, a, 1.0)[cells // 2] - data,
                0.05,
                0.95,
                xtol=1e-13,
            )
            spatial_rows.append(
                dict(
                    alpha_true=0.5,
                    cells=cells,
                    jump_value=jump_value,
                    initial_discrete_integral=float(grid.h * np.sum(initial)),
                    observation_error=observation - data,
                    alpha_found=estimate,
                    alpha_error=abs(estimate - 0.5),
                )
            )
    write_csv(output / "time_refinement.csv", temporal_rows)
    write_csv(output / "space_refinement_exact_time.csv", spatial_rows)
    print(output)


if __name__ == "__main__":
    main()
