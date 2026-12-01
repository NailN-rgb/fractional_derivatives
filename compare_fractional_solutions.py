"""Сравнение численного решения и непрерывного спектрального ряда.

OPENBLAS_NUM_THREADS=1 .venv/bin/python compare_fractional_solutions.py
Результаты: comparison_results/spatial_spectral/ (отдельно от practice_results).
"""

import argparse
import csv
import json
from importlib.metadata import version
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.core import Discretization, uniform_space, uniform_time
from src.forward.solver import solve
from src.verification import (
    ConstantDiffusionSpectrum, QuadraticDiffusionSpectrum, SpectralReference,
)

ALPHAS = (0.3, 0.5, 0.7, 1.0)
BETAS = (1.2, 1.5, 1.8, 2.0)
GRIDS = ((20, 40), (40, 80), (80, 160))
FINAL_TIME = 0.1
MODES = 256


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(output):
    output.mkdir(parents=True, exist_ok=True)
    spectra = {
        "constant": ConstantDiffusionSpectrum(),
        "variable": QuadraticDiffusionSpectrum(),
    }
    labels = {"constant": r"$k(x)=1$", "variable": r"$k(x)=(1+x)^2$"}
    metrics, profiles, refinement = [], [], []
    plot_data = {}
    dense_x = np.linspace(0, 1, 801)
    for case, spectrum in spectra.items():
        for alpha in ALPHAS:
            for beta in BETAS:
                ref = SpectralReference(
                    spectrum, alpha, beta, lambda c: c[0] * (1 - c[0]), n_modes=MODES,
                )
                refined_ref = ref.with_modes(2 * MODES)
                exact_dense = ref.exact((dense_x,), FINAL_TIME)
                truncation = float(np.max(np.abs(
                    exact_dense - refined_ref.exact((dense_x,), FINAL_TIME))))
                errors = []
                for cells, steps in GRIDS:
                    space, time = uniform_space(1, cells), uniform_time(FINAL_TIME, steps)
                    sol = solve(ref.problem(FINAL_TIME), Discretization(space, time))
                    exact = ref.exact(space.coords, FINAL_TIME)
                    difference = sol.final() - exact
                    error = float(np.max(np.abs(difference)))
                    errors.append(error)
                    initial_error = float(np.max(np.abs(sol.u[0] - space.x*(1-space.x))))
                    boundary_error = float(np.max(np.abs(sol.u[:, [0, -1]])))
                    if not np.all(np.isfinite(sol.u)) or initial_error > 1e-14 or boundary_error > 1e-12:
                        raise AssertionError(f"Нарушение начальных/граничных условий: {case,alpha,beta}")
                    refinement.append(dict(case=case, alpha=alpha, beta=beta, cells=cells,
                                           steps=steps, max_error=error, initial_error=initial_error,
                                           boundary_error=boundary_error))
                # Сохраняем последний (самый мелкий) расчёт.
                if not errors[2] < errors[1] < errors[0]:
                    raise AssertionError(f"Ошибка не убывает: {case,alpha,beta,errors}")
                if truncation > 1e-8 or truncation > 0.001 * error:
                    raise AssertionError(f"Недостаточно мод: {case,alpha,beta,truncation,error}")
                if error >= 0.001:
                    raise AssertionError(f"Ошибка выше допуска 0.001: {case,alpha,beta,error}")
                relative = error / float(np.max(np.abs(exact)))
                metrics.append(dict(case=case, alpha=alpha, beta=beta, cells=cells,
                                    steps=steps, max_error=error,
                                    l2_error=float(np.sqrt(space.h*np.sum(difference**2))),
                                    relative_max_error=relative,
                                    reference_difference=truncation,
                                    max_coefficient_quad_error=float(np.max(ref.coefficient_errors)),
                                    refinement_ratio=errors[0]/errors[2]))
                for x, numerical, analytical, delta in zip(space.x, sol.final(), exact, difference):
                    profiles.append(dict(case=case, alpha=alpha, beta=beta, x=float(x),
                                         numerical=float(numerical), exact_series=float(analytical),
                                         signed_error=float(delta), abs_error=float(abs(delta))))
                plot_data[case, alpha, beta] = (space.x, sol.final(), exact_dense, difference)
        print(f"{case}: завершено 16 комбинаций порядков, по три сетки", flush=True)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    colors = ["#0072B2", "#D55E00", "#009E73", "#9C4F96"]
    for case in spectra:
        fig, axes = plt.subplots(4, 2, figsize=(12, 13), constrained_layout=True)
        fig.suptitle(
            f"Численное решение и точный спектральный ряд · {labels[case]}\n"
            r"$u_0=x(1-x)$, $L=1$, $T=0.1$, $f=0$ · нулевые границы"
            "\n80 ячеек, 160 шагов времени · эталон: 256 мод"
            "\nСлева: линии — точный ряд, кружки — численное решение",
            fontsize=14,
        )
        for row, alpha in enumerate(ALPHAS):
            left, right = axes[row]
            for beta, color in zip(BETAS, colors):
                x, numerical, exact_dense, error = plot_data[case, alpha, beta]
                left.plot(dense_x, exact_dense, color=color, lw=1.8, label=fr"$\beta={beta:g}$")
                left.plot(x[::4], numerical[::4], linestyle="none", marker="o",
                          markersize=3.6, markerfacecolor="none", markeredgewidth=0.9, color=color)
                right.plot(x, error, color=color, lw=1.8)
            left.set_title(fr"$\alpha={alpha:g}$ · решения", loc="left")
            right.set_title(fr"$\alpha={alpha:g}$ · знаковая погрешность", loc="left")
            left.set_ylabel(r"$u(x,T)$")
            left.set_ylim(bottom=0)
            right.set_ylabel(r"$u_h(x,T)-u_{\rm exact}(x,T)$")
            right.axhline(0, color="#444444", lw=0.6)
            right.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
            for ax in (left, right):
                ax.set_xlabel("x")
                ax.set_xlim(0, 1)
                ax.grid(alpha=0.2)
            if row == 0:
                left.legend(loc="upper right", fontsize=9)

        fig.savefig(output / f"{case}_solutions_errors.png", dpi=180)
        fig.savefig(output / f"{case}_solutions_errors.pdf")
        plt.close(fig)

    # Компактное сравнение максимальных абсолютных ошибок для всех порядков.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    alpha_colors = ["#0072B2", "#D55E00", "#009E73", "#333333"]
    for ax, case in zip(axes, spectra):
        for alpha, color in zip(ALPHAS, alpha_colors):
            rows = [r for r in metrics if r["case"] == case and r["alpha"] == alpha]
            ax.semilogy(BETAS, [r["max_error"] for r in rows], "o-", color=color,
                        label=fr"$\alpha={alpha:g}$")
        ax.set_title(labels[case])
        ax.set_xlabel(r"Пространственный порядок $\beta$")
        ax.set_ylabel(r"$\max_i |u_h(x_i,T)-u_{\rm exact}(x_i,T)|$")
        ax.set_xticks(BETAS)
        ax.grid(alpha=0.25, which="both")
        ax.legend()
    fig.suptitle("Максимальная погрешность · T=0.1 · 80 ячеек / 160 шагов", fontsize=13)
    fig.savefig(output / "max_errors.png", dpi=180)
    fig.savefig(output / "max_errors.pdf")
    plt.close(fig)

    write_csv(output / "metrics.csv", metrics)
    write_csv(output / "profiles.csv", profiles)
    write_csv(output / "refinement.csv", refinement)
    metadata = dict(model="D_t^alpha u = -[-d/dx(k(x)d/dx)]^(beta/2)u",
                    length=1, final_time=FINAL_TIME, initial="x*(1-x)", source=0, boundaries=0,
                    alphas=ALPHAS, betas=BETAS, grids=GRIDS, modes=MODES,
                    reference_check_modes=2*MODES, reference_check_points=len(dense_x), quad_tol=1e-11,
                    error_definition="numerical minus continuous spectral series at grid nodes",
                    criteria=dict(final_max_error=0.001, reference_difference=1e-8,
                                  reference_to_numerical_error=0.001, initial_error=1e-14, boundary_error=1e-12,
                                  refinement="strict decrease on each refinement"),
                    versions={name: version(name) for name in ("numpy", "scipy", "matplotlib", "pymittagleffler")})
    (output / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    for case in spectra:
        rows = [r for r in metrics if r["case"] == case]
        print(f"{case}: max error range {min(r['max_error'] for r in rows):.6e} .. "
              f"{max(r['max_error'] for r in rows):.6e}")
    print(f"Max reference difference: {max(r['reference_difference'] for r in metrics):.6e}")
    print(f"Min refinement improvement: {min(r['refinement_ratio'] for r in metrics):.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("comparison_results/spatial_spectral"))
    main(parser.parse_args().output)
