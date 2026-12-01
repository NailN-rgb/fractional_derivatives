"""Непрерывное точное решение в виде ряда и сравнение с сеточным расчётом.

OPENBLAS_NUM_THREADS=1 .venv/bin/python exact_solution_example.py
Вывод только в stdout; файлы предыдущих экспериментов не перезаписываются.
"""

import numpy as np

from src.verification import (
    ConstantDiffusionSpectrum, QuadraticDiffusionSpectrum,
    SpectralReference, final_error,
)


def main():
    for spectrum in [ConstantDiffusionSpectrum(), QuadraticDiffusionSpectrum()]:
        ref = SpectralReference(
            spectrum=spectrum, alpha=0.5, beta=1.5,
            u0_fn=lambda c: c[0] * (1 - c[0]), n_modes=128,
        )
        print(f"\n{spectrum}: alpha=0.5, beta=1.5, u0=x(1-x), f=0, T=0.1")
        x = np.linspace(0, 1, 81)
        print(f"u(0.5,0.1) = {ref.exact((np.array([0.5]),), 0.1)[0]:.12g}")
        print(f"max difference 128/256 modes = {ref.truncation_difference((x,), 0.1):.6e}")
        print("cells  time_steps  final_max_error")
        for cells, steps in [(20, 40), (40, 80), (80, 160)]:
            print(f"{cells:5d}  {steps:10d}  {final_error(ref, cells, steps, 0.1):.6e}")


if __name__ == "__main__":
    main()
