"""Воспроизводимые проверки восстановления alpha; результаты выводятся в stdout.

Запуск: .venv/bin/python identify_alpha_example.py
"""

from dataclasses import replace

import numpy as np
from scipy.special import erfcx

from src.core import Discretization, uniform_space, uniform_time
from src.core.problem import Problem
from src.forward.solver import solve
from src.inverce.identify import identify_alpha
from src.inverce.observation import FinalPointObservation


def main() -> None:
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
    observation = FinalPointObservation(10)
    print("Модель: L=1, D=1, T=0.1, u0=sin(pi*x), нулевые границы, xi=0.5")
    print("Синтетические данные: 20 ячеек, 40 шагов; старты 0.05, 0.95; допуск 1e-11")
    print("alpha_true  alpha_found  abs_error     residual      solves  status")
    for alpha in (0.1, 0.3, 0.5, 0.7, 0.9):
        data = observation(solve(replace(problem, alpha=alpha), disc))
        result = identify_alpha(
            problem,
            disc,
            observation,
            data,
            0.05,
            0.95,
            residual_tol=1e-11,
        )
        print(
            f"{alpha:10.2f}  {result.alpha:11.8f}  {abs(result.alpha - alpha):.3e}  "
            f"{result.residual:+.3e}  {result.n_solves:6d}  {result.stop_reason}"
        )

    data = float(erfcx(np.pi**2 * np.sqrt(problem.final_time)))
    print("\nАналитические данные: alpha_true=0.5, d=erfcx(pi^2*sqrt(T))")
    print("Старты 0.3, 0.7; допуск невязки 1e-11")
    print("cells  steps  alpha_found  abs_error     residual      status")
    for cells, steps in ((20, 40), (40, 80), (80, 160)):
        disc = Discretization(uniform_space(1.0, cells), uniform_time(0.1, steps))
        result = identify_alpha(
            problem,
            disc,
            FinalPointObservation(cells // 2),
            data,
            0.3,
            0.7,
            residual_tol=1e-11,
        )
        print(
            f"{cells:5d}  {steps:5d}  {result.alpha:11.8f}  "
            f"{abs(result.alpha - 0.5):.3e}  {result.residual:+.3e}  {result.stop_reason}"
        )


if __name__ == "__main__":
    main()
