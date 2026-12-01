"""Reproduce spatial error plots: OPENBLAS_NUM_THREADS=1 .venv/bin/python plot_spatial_refinement.py."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.core import Discretization, uniform_space, uniform_time
from src.core.problem import Problem
from src.forward.solver import solve
from src.operators.spectral_diffusion1d import SpectralDiffusion1D
from src.verification.spatial_spectral import coefficient, mode, eigenvalue

BETAS = (1.5, 1.9, 2.0)
CELLS = (20, 40, 80, 160)
T = 0.01
STEPS = 65536
OUT = Path('comparison_results/spatial_refinement')


def basis(x, variable):
    if variable:
        return np.column_stack([mode((x,), n) for n in (1, 3)])
    values = np.sin(np.outer(x, np.array([1, 3])*np.pi))
    values[(x == 0) | (x == 1)] = 0
    return values


def save_csv(name, rows):
    with (OUT/name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_convergence(metrics):
    figure, ax = plt.subplots(figsize=(7, 4.7), constrained_layout=True)
    for beta in BETAS:
        rows = [r for r in metrics if r['case'] == 'constant' and float(r['beta']) == beta]
        rows.sort(key=lambda r: float(r['h']), reverse=True)
        ax.loglog([float(r['h']) for r in rows], [float(r['linf']) for r in rows],
                  'o-', label=fr'$\beta={beta:g},\ p={float(rows[-1]["order"]):.3f}$')
    ax.set(title=r'$k=1$', xlabel='Шаг h', ylabel=r'$\max_i |u_h(x_i,T)-u(x_i,T)|$')
    ax.grid(which='both', alpha=.25)
    ax.legend(fontsize=9)
    figure.suptitle('Зависимость погрешности от пространственного шага')
    for ext in ('png', 'pdf'):
        figure.savefig(OUT/f'convergence.{ext}', dpi=180)
    plt.close(figure)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11})
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), constrained_layout=True)
    solutions, sa = plt.subplots(1, 2, figsize=(12, 4.7), constrained_layout=True)
    metrics, profiles = [], []
    amps = np.array([1., .2])
    for col, variable in enumerate((False, True)):
        case = 'variable' if variable else 'constant'
        label = r'$k(x)=(1+x)^2$' if variable else r'$k=1$'
        k = coefficient if variable else 1.
        lam = np.array([eigenvalue(n) for n in (1, 3)]) if variable else (np.array([1, 3])*np.pi)**2
        for row, beta in enumerate(BETAS):
            previous = None
            errors = []
            for cells in CELLS:
                grid = uniform_space(1., cells)
                initial = lambda c: basis(c[0], variable) @ amps
                problem = Problem(1., T, 1., k, initial, lambda t: 0., lambda t: 0., beta=beta)
                sol = solve(problem, Discretization(grid, uniform_time(T, STEPS)))
                exact = basis(grid.x, variable) @ (amps*np.exp(-T*lam**(beta/2)))
                op = SpectralDiffusion1D(grid, k, beta)
                semi = np.zeros_like(exact)
                semi[1:-1] = op.eigenvectors @ (np.exp(-T*op.eigenvalues)*(op.eigenvectors.T @ initial(grid.coords)[1:-1]))
                delta = sol.final()-exact
                error = float(np.max(np.abs(delta)))
                spatial = float(np.max(np.abs(semi-exact)))
                temporal = float(np.max(np.abs(sol.final()-semi)))
                order = float(np.log2(previous/error)) if previous is not None else None
                assert np.all(np.isfinite(sol.u))
                assert np.max(np.abs(sol.u[:, [0, -1]])) < 1e-12
                assert np.max(np.abs(sol.u[0]-initial(grid.coords))) < 1e-12
                assert temporal < .05*spatial, (case, beta, cells, temporal/spatial)
                if order is not None:
                    assert 1.85 < order < 2.15, (case, beta, cells, order)
                metrics.append(dict(case=case, beta=beta, cells=cells, h=grid.h, tau=T/STEPS,
                                    linf=error, l2=float(np.sqrt(grid.h*np.sum(delta**2))),
                                    spatial_only=spatial, temporal_difference=temporal,
                                    temporal_to_spatial=temporal/spatial, order=order))
                profiles.extend(dict(case=case, beta=beta, cells=cells, x=float(x), numerical=float(u),
                                     exact=float(v), signed_error=float(e))
                                for x, u, v, e in zip(grid.x, sol.final(), exact, delta))
                axes[row, col].plot(grid.x, delta, label=f'h=1/{cells}')
                previous = error
                errors.append(error)
            ax = axes[row, col]
            ax.set(title=label+fr', $\beta={beta:g}$', xlabel='x', ylabel=r'$u_h(x,T)-u(x,T)$')
            ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
            ax.grid(alpha=.25)
            ax.legend(fontsize=9, ncol=2)
            dense = np.linspace(0, 1, 1001)
            line, = sa[col].plot(dense, basis(dense, variable)@(amps*np.exp(-T*lam**(beta/2))), label=fr'Точное, $\beta={beta:g}$')
            sa[col].plot(grid.x[::8], sol.final()[::8], 'o', ms=4, fillstyle='none', color=line.get_color())
            print(case, beta, 'errors=', errors, 'last order=', order, flush=True)
        sa[col].set(title=label, xlabel='x', ylabel='u(x,T)')
        for ax in (sa[col],):
            ax.grid(which='both', alpha=.25)
            ax.legend(fontsize=9)
    fig.suptitle(r'Профили погрешности: $\alpha=1$, $T=0.01$, $\tau=T/65536$')
    plot_convergence(metrics)
    solutions.suptitle('Решения: линии — точные, маркеры — численные (h=1/160)')
    for name, figure in [('error_profiles', fig), ('solutions', solutions)]:
        for ext in ('png', 'pdf'):
            figure.savefig(OUT/f'{name}.{ext}', dpi=180)
        plt.close(figure)
    save_csv('metrics.csv', metrics)
    save_csv('profiles.csv', profiles)
    (OUT/'parameters.json').write_text(json.dumps(dict(alpha=1, betas=BETAS, cells=CELLS,
        final_time=T, steps=STEPS, modes=[1, 3], amplitudes=amps.tolist(),
        equation='u_t = -A_k^(beta/2) u; A_k=-d_x(k d_x), x in (0,1), f=0',
        boundaries='u(0,t)=u(1,t)=0',
        exact='sum a_n phi_n(x) exp(-T lambda_n^(beta/2))',
        constant_basis='phi_n=sin(n*pi*x), lambda_n=(n*pi)^2',
        variable_basis='phi_n=sin(n*pi*log(1+x)/log(2))/sqrt(1+x), lambda_n=1/4+(n*pi/log(2))^2',
        checks='initial/boundary <1e-12; temporal/spatial <0.05; each observed order in (1.85,2.15)',
        temporal_control='Compare full implicit solver to exact-in-time evolution of the same spatial matrix; continuous exact solution is independent of the matrix.'), indent=2)+'\n')


if __name__ == '__main__':
    main()
