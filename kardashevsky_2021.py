"""Воспроизведение примеров статьи, проверка эталона и диагностика различий.

Запуск: .venv/bin/python kardashevsky_2021.py
Результаты: inverse_results/kardashevsky_2021/ (или --output PATH).
"""

import argparse
import csv
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np

from src.core import Discretization, uniform_space, uniform_time
from src.core.problem import Problem
from src.inverce.identify import identify_alpha
from src.inverce.observation import FinalPointObservation
from src.verification.fourier import FourierReference
from src.verification.kardashevsky import (
    ALPHAS,
    PAPER_ESTIMATES,
    initial_profile,
    reference_value,
)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(output: Path, plot: bool = False) -> None:
    output.mkdir(parents=True, exist_ok=True)
    history = []

    def recover(case, alpha, data, cells, steps, starts, experiment, jump_value=1.0):
        problem = Problem(
            length=1.0,
            final_time=1.0,
            alpha=alpha,
            diffusion=1.0,
            u0=initial_profile(case, jump_value),
            bc_left=lambda t: 0.0,
            bc_right=lambda t: 0.0,
        )
        disc = Discretization(uniform_space(1.0, cells), uniform_time(1.0, steps))
        result = identify_alpha(
            problem,
            disc,
            FinalPointObservation(cells // 2),
            data,
            *starts,
            max_iter=30,
            residual_tol=1e-11,
        )
        row = dict(
            experiment=experiment,
            case=case,
            alpha_true=alpha,
            cells=cells,
            steps=steps,
            jump_value=jump_value,
            alpha_start=starts[0],
            alpha_next=starts[1],
            observation=data,
            alpha_found=result.alpha,
            alpha_error=abs(result.alpha - alpha),
            residual=result.residual,
            n_solves=result.n_solves,
            status=result.stop_reason,
        )
        for i, item in enumerate(result.history):
            history.append(
                dict(
                    experiment=experiment,
                    case=case,
                    alpha_true=alpha,
                    cells=cells,
                    steps=steps,
                    jump_value=jump_value,
                    alpha_start=starts[0],
                    alpha_next=starts[1],
                    solve_index=i,
                    alpha=item.alpha,
                    residual=item.residual,
                )
            )
        return row

    reference_rows, recovery_rows, start_rows, diagnostic_rows = [], [], [], []
    for case in ("smooth", "step"):
        for i, alpha in enumerate(ALPHAS):
            data = reference_value(case, alpha, 4096)
            for modes in (512, 1024, 2048, 4096):
                value = reference_value(case, alpha, modes)
                reference_rows.append(
                    dict(
                        case=case,
                        alpha=alpha,
                        n_modes=modes,
                        observation=value,
                        difference_from_4096=abs(value - data),
                    )
                )
            for cells in (50, 100, 200):
                row = recover(
                    case, alpha, data, cells, cells, (0.05, 0.95), "refinement"
                )
                row["paper_alpha_50"] = PAPER_ESTIMATES[case][i]
                # Сравнение с таблицей статьи имеет смысл только на сетке 50/50.
                row["difference_from_paper"] = (
                    row["alpha_found"] - PAPER_ESTIMATES[case][i] if cells == 50 else ""
                )
                recovery_rows.append(row)
                print(
                    case,
                    alpha,
                    cells,
                    f"alpha={row['alpha_found']:.9f}",
                    row["status"],
                    flush=True,
                )
            for starts in ((0.05, 0.95), (0.95, 0.05), (0.2, 0.8), (0.8, 0.2)):
                start_rows.append(recover(case, alpha, data, 50, 50, starts, "starts"))

            # Контролируемое изменение двух независимых деталей: значения на
            # скачках и коэффициенты непрерывного ряда против DST по сетке 50.
            for jump_value in (1.0,) if case == "smooth" else (1.0, 0.5, 0.0):
                ref = FourierReference(
                    1.0,
                    alpha,
                    1.0,
                    initial_profile(case, jump_value),
                    mode="continuous",
                )
                sampled_data = float(ref.exact(1.0, uniform_space(1.0, 50))[25])
                for label, value in (
                    ("continuous", data),
                    ("sampled_dst", sampled_data),
                ):
                    row = recover(
                        case, alpha, value, 50, 50, (0.05, 0.95), label, jump_value
                    )
                    row["data_difference_from_continuous"] = value - data
                    row["paper_alpha"] = PAPER_ESTIMATES[case][i]
                    row["difference_from_paper"] = (
                        row["alpha_found"] - PAPER_ESTIMATES[case][i]
                    )
                    diagnostic_rows.append(row)

    for name, rows in (
        ("reference", reference_rows),
        ("recovery", recovery_rows),
        ("initial_guesses", start_rows),
        ("diagnostics", diagnostic_rows),
        ("iterations", history),
    ):
        write_csv(output / f"{name}.csv", rows)
    metadata = dict(
        source_doi="10.1088/1742-6596/1715/1/012035",
        length=1.0,
        diffusion=1.0,
        final_time=1.0,
        observation_x=0.5,
        reference_modes=4096,
        residual_tol=1e-11,
        alpha_tol=1e-12,
        bounds=[1e-6, 1.0],
        max_iter=30,
        stepper="implicit",
        memory="auto",
        baseline_starts=[0.05, 0.95],
        reference="Continuous sine coefficients; pymittagleffler; no forward-grid samples",
        jump_value_baseline=1.0,
        packages={
            name: version(name) for name in ("numpy", "scipy", "pymittagleffler")
        },
        caveat="Paper does not specify Fourier mode count, coefficient computation or concrete secant starts/tolerance.",
    )
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    if plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for ax, case, title in zip(
            axes,
            ("smooth", "step"),
            ("Гладкое начальное условие", "Разрывное начальное условие"),
        ):
            for cells in (50, 100, 200):
                rows = [
                    r
                    for r in recovery_rows
                    if r["case"] == case and r["cells"] == cells
                ]
                ax.semilogy(
                    ALPHAS,
                    [r["alpha_error"] for r in rows],
                    "o-",
                    label=f"{cells} ячеек / {cells} шагов",
                )
            ax.semilogy(
                ALPHAS,
                np.abs(np.array(PAPER_ESTIMATES[case]) - ALPHAS),
                "k--",
                label="Таблица статьи (50/50)",
            )
            ax.set_title(title)
            ax.set_xlabel("Истинный порядок α")
            ax.grid(True, which="both", alpha=0.3)
            ax.legend(fontsize=8)
        axes[0].set_ylabel("Абсолютная ошибка восстановленного α")
        fig.suptitle("Независимые непрерывные наблюдения: L = D = T = 1, ξ = 0.5")
        fig.tight_layout()
        fig.savefig(output / "alpha_errors.png", dpi=160)
        plt.close(fig)
    print(f"CSV и параметры сохранены: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent
        / "inverse_results"
        / "kardashevsky_2021",
    )
    parser.add_argument(
        "--plot", action="store_true", help="построить график (нужен matplotlib)"
    )
    args = parser.parse_args()
    run(args.output, args.plot)
