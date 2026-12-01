"""Spatial refinement for Caputo diffusion with a smooth manufactured solution.
Run: OPENBLAS_NUM_THREADS=1 .venv/bin/python plot_time_fractional_refinement.py
"""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gamma
from src.core import Discretization, uniform_space, uniform_time
from src.core.problem import Problem
from src.forward.solver import solve

OUT = Path('comparison_results/time_fractional_refinement')
ALPHAS = (0.3, 0.7, 1.)
CELLS = (20, 40, 80, 160)
T = 1.
STEPS = (512, 1024)


def shape(coords):
    x = coords[0]
    return np.sin(np.pi*x)+.2*np.sin(3*np.pi*x)


def source(alpha):
    def evaluate(coords, t):
        x = coords[0]
        return t**(1-alpha)/gamma(2-alpha)*shape(coords) + t*np.pi**2*(np.sin(np.pi*x)+1.8*np.sin(3*np.pi*x))
    return evaluate


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11})
    fig, ax = plt.subplots(figsize=(7, 4.7), constrained_layout=True)
    rows = []
    for alpha in ALPHAS:
        errors = []
        previous = None
        for cells in CELLS:
            grid = uniform_space(1., cells)
            problem = Problem(1., T, alpha, 1., lambda c: np.zeros_like(c[0]),
                              lambda t: 0., lambda t: 0., source=source(alpha), beta=2.)
            finals = []
            for steps in STEPS:
                sol = solve(problem, Discretization(grid, uniform_time(T, steps)))
                assert np.all(np.isfinite(sol.u))
                assert np.max(np.abs(sol.u[:, [0, -1]])) < 1e-12
                assert np.max(np.abs(sol.u[0])) < 1e-12
                finals.append(sol.final())
            error = float(np.max(np.abs(finals[-1]-T*shape(grid.coords))))
            temporal_difference = float(np.max(np.abs(finals[-1]-finals[0])))
            order = None if previous is None else float(np.log2(previous/error))
            assert temporal_difference < .05*error
            if order is not None:
                assert 1.9 < order < 2.1
            # Independent continuous PDE residual via analytic Caputo derivative and Laplacian.
            residual = T**(1-alpha)/gamma(2-alpha)*shape(grid.coords) - (
                -T*np.pi**2*(np.sin(np.pi*grid.x)+1.8*np.sin(3*np.pi*grid.x)) + source(alpha)(grid.coords, T))
            assert np.max(np.abs(residual)) < 1e-12
            rows.append(dict(alpha=alpha, beta=2., cells=cells, h=grid.h, steps=STEPS[-1],
                             tau=T/STEPS[-1], linf=error, order=order,
                             time_refinement_difference=temporal_difference,
                             time_refinement_ratio=temporal_difference/error))
            errors.append(error)
            previous = error
        style, marker, size = {0.3: ('-', 'o', 9), 0.7: ('--', 's', 6), 1.: (':', '^', 4)}[alpha]
        ax.loglog(1/np.array(CELLS), errors, linestyle=style, marker=marker,
                  markersize=size, markerfacecolor='none', label=fr'$\alpha={alpha:g}$')
        print(alpha, errors, 'last order:', order, flush=True)
    ax.set(title=r'$k=1,\ \beta=2$', xlabel='Шаг h', ylabel=r'$\max_i |u_h(x_i,T)-u(x_i,T)|$')
    ax.grid(which='both', alpha=.25)
    ax.legend(fontsize=9)
    fig.suptitle('Зависимость погрешности от пространственного шага')
    for ext in ('png', 'pdf'):
        fig.savefig(OUT/f'convergence.{ext}', dpi=180)
    plt.close(fig)
    with (OUT/'metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT/'parameters.json').write_text(json.dumps(dict(
        equation='Caputo D_t^alpha u = u_xx + f', alpha=ALPHAS, beta=2, diffusion=1,
        length=1, final_time=T, cells=CELLS, time_steps=STEPS,
        exact='u=t*(sin(pi*x)+0.2*sin(3*pi*x))',
        source='f=t^(1-alpha)/Gamma(2-alpha)*(sin(pi*x)+0.2*sin(3*pi*x)) + t*pi^2*(sin(pi*x)+1.8*sin(3*pi*x))',
        initial='u(x,0)=0', boundaries='u(0,t)=u(1,t)=0',
        checks='finite solution; IC/BC and analytic PDE residual <1e-12; orders between 1.9 and 2.1; time refinement difference <5% of error',
        limitation='Smooth manufactured solution; source depends on alpha. Time refinement difference is an empirical check, not a rigorous temporal error bound.'), indent=2)+'\n')


if __name__ == '__main__':
    main()
