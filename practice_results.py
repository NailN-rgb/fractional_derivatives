"""Reproducible manufactured-solution checks for the practice report."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.core import Discretization, uniform_space, uniform_time
from src.forward.solver import solve
from src.verification import SeparableMMS

OUT = Path(__file__).resolve().parent / "practice_results"
ALPHA, T, D = 0.7, 0.1, 1.0
ref = SeparableMMS(length=1.0, alpha=ALPHA, diffusion=D, sigma=2.0)

def calculate(cells, steps, discrete_source):
    space = uniform_space(1.0, cells)
    disc = Discretization(space=space, time=uniform_time(T, steps), stepper="implicit")
    problem = ref.problem(T, space if discrete_source else None)
    sol = solve(problem, disc)
    return float(np.max(np.abs(sol.final() - ref.exact(space.coords, T))))

def write_table(name, rows):
    path = OUT / name
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["alpha", "final_time", "diffusion", "cells", "steps", "h", "tau", "max_error", "observed_order"])
        writer.writerows(rows)
    print(path)
    for row in rows:
        print(row)

def plot_table(name, rows, axis_index, xlabel):
    x = [row[axis_index] for row in rows]
    y = [row[7] for row in rows]
    fig, ax = plt.subplots()
    ax.loglog(x, y, "o-")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Максимальная ошибка")
    ax.set_title("Неявная схема, alpha = 0.7, T = 0.1")
    ax.grid(True, which="both", alpha=0.35)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=160)
    plt.close(fig)

def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    previous = None
    for steps in (20, 40, 80, 160):
        cells = 20
        err = calculate(cells, steps, True)
        order = "" if previous is None else np.log2(previous / err)
        rows.append([ALPHA, T, D, cells, steps, 1/cells, T/steps, err, order])
        previous = err
    write_table("time_convergence.csv", rows)
    plot_table("time_convergence.png", rows, 6, "Шаг по времени")
    rows = []
    previous = None
    for cells in (10, 20, 40, 80):
        steps = 320
        err = calculate(cells, steps, False)
        order = "" if previous is None else np.log2(previous / err)
        rows.append([ALPHA, T, D, cells, steps, 1/cells, T/steps, err, order])
        previous = err
    write_table("space_convergence.csv", rows)
    plot_table("space_convergence.png", rows, 5, "Шаг по пространству")

if __name__ == "__main__":
    main()
