"""Temporal convergence: OPENBLAS_NUM_THREADS=1 .venv/bin/python plot_temporal_refinement.py."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from src.core import Discretization, uniform_space, uniform_time
from src.forward.solver import solve
from src.verification.mms import SeparableMMS

OUT = Path('comparison_results/temporal_refinement')
ALPHAS = (0.3, 0.7, 1.)
STEPS = (20, 40, 80, 160)
CELLS = {0.3: (4096, 8192), 0.7: (1024, 2048), 1.: (1024, 2048)}
T = 1.


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11})
    fig, ax = plt.subplots(figsize=(7, 4.7), constrained_layout=True)
    rows = []
    for alpha in ALPHAS:
        ref = SeparableMMS(length=1., alpha=alpha, diffusion=1., sigma=2.)
        errors = []
        for steps in STEPS:
            finals = []
            boundary_error = 0.
            for cells in CELLS[alpha]:
                grid = uniform_space(1., cells)
                sol = solve(ref.problem(T), Discretization(grid, uniform_time(T, steps)))
                assert np.all(np.isfinite(sol.u))
                boundary_error = max(boundary_error, float(np.max(np.abs(sol.u[:, [0, -1]]))))
                assert boundary_error < 1e-8
                assert np.max(np.abs(sol.u[0]-ref.exact(grid.coords, 0))) < 1e-12
                finals.append(sol.final())
            error = float(np.max(np.abs(finals[-1]-ref.exact(grid.coords, T))))
            space_difference = float(np.max(np.abs(finals[0]-finals[1][::2])))
            order = float(np.log2(errors[-1]/error)) if errors else None
            assert space_difference < .05*error, (alpha, steps, space_difference/error)
            if order is not None:
                assert abs(order-(2-alpha)) < .12, (alpha, steps, order)
            errors.append(error)
            rows.append(dict(alpha=alpha, beta=2, steps=steps, tau=T/steps,
                             cells=CELLS[alpha][-1], h=1/CELLS[alpha][-1], linf=error, order=order,
                             boundary_error=boundary_error,
                             space_refinement_difference=space_difference,
                             space_refinement_ratio=space_difference/error))
        ax.loglog(T/np.array(STEPS), errors, 'o-', label=fr'$\alpha={alpha:g},\ p={order:.3f}$')
        print(alpha, errors, 'last order:', order, flush=True)
    ax.set(title=r'$k=1,\ \beta=2$', xlabel=r'Временной шаг $\tau$',
           ylabel=r'$\max_i |u_{h,\tau}(x_i,T)-u(x_i,T)|$')
    ax.grid(which='both', alpha=.25)
    ax.legend(fontsize=9)
    fig.suptitle('Зависимость погрешности от временного шага')
    for ext in ('png', 'pdf'):
        fig.savefig(OUT/f'convergence.{ext}', dpi=180)
    plt.close(fig)
    with (OUT/'metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT/'parameters.json').write_text(json.dumps(dict(
        equation='Caputo D_t^alpha u = u_xx + f', alphas=ALPHAS, beta=2, diffusion=1,
        length=1, final_time=T, cells=CELLS, steps=STEPS,
        exact='u=(1+t^2)*sin(pi*x)',
        source='f=(2*t^(2-alpha)/Gamma(3-alpha)+pi^2*(1+t^2))*sin(pi*x)',
        initial='sin(pi*x)', boundaries='zero Dirichlet',
        expected_order='2-alpha for this smooth L1 test; 1 for implicit Euler at alpha=1',
        checks='IC <1e-12; BC <1e-8 (banded solver rounding on fine grids); finite solution; abs(observed_order-(2-alpha))<0.12; spatial refinement difference <5% of error',
        limitation='Spatial refinement difference is empirical, not a rigorous bound. This smooth manufactured test does not imply the same rate for nonsmooth free fractional decay.'), indent=2)+'\n')


if __name__ == '__main__':
    main()
