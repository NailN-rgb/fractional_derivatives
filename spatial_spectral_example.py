"""Воспроизводимые проверки спектральной пространственной диффузии.

Запуск: OPENBLAS_NUM_THREADS=1 .venv/bin/python spatial_spectral_example.py
Результаты только в stdout; существующие каталоги результатов не меняются.
"""

import numpy as np

from src.core import Discretization, uniform_space, uniform_time
from src.forward.solver import solve
from src.operators.spectral_diffusion1d import SpectralDiffusion1D
from src.verification.spatial_spectral import coefficient, decay, eigenvalue, mode, model_problem


def main():
    print("k(x)=(1+x)^2, L=1, homogeneous Dirichlet; continuous analytic eigenmode")
    print("Spatial operator: weighted L2 error, N=20,40,80 (no time discretization)")
    for beta in [1.2, 1.5, 1.8, 2.0]:
        errors = []
        for cells in [20, 40, 80]:
            grid = uniform_space(1.0, cells)
            op = SpectralDiffusion1D(grid, coefficient, beta)
            phi = mode(grid.coords)
            error = op.matvec(phi, 0) + eigenvalue() ** (beta / 2) * phi
            errors.append(np.sqrt(grid.h) * np.linalg.norm(error))
        rates = np.log2(np.array(errors[:-1]) / errors[1:])
        print(f"beta={beta}: errors={errors}; rates={rates.tolist()}")

    print("\nUnforced decay: final max error, T=0.1, (N,M)=(20,40),(40,80),(80,160)")
    for alpha in [0.5, 1.0]:
        for beta in [1.2, 1.5, 1.8, 2.0]:
            p = model_problem(alpha, beta)
            errors = []
            for cells, steps in [(20, 40), (40, 80), (80, 160)]:
                disc = Discretization(uniform_space(1.0, cells), uniform_time(0.1, steps))
                sol = solve(p, disc)
                errors.append(float(np.max(np.abs(sol.final() - decay(disc.space.coords, 0.1, alpha, beta)))))
            print(f"alpha={alpha}, beta={beta}: errors={errors}")

    print("\nManufactured u=t^2*phi: final max error, T=1, beta=1.5, N=320, M=10,20,40")
    for alpha in [0.5, 1.0]:
        p = model_problem(alpha, 1.5, final_time=1.0, manufactured=True)
        errors = []
        for steps in [10, 20, 40]:
            disc = Discretization(uniform_space(1.0, 320), uniform_time(1.0, steps))
            sol = solve(p, disc)
            errors.append(float(np.max(np.abs(sol.final() - mode(disc.space.coords)))))
        rates = np.log2(np.array(errors[:-1]) / errors[1:])
        print(f"alpha={alpha}: errors={errors}; rates={rates.tolist()}")


if __name__ == "__main__":
    main()
