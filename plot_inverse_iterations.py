"""Kardashevsky 2021 inverse-order iteration errors.
Run: OPENBLAS_NUM_THREADS=1 .venv/bin/python plot_inverse_iterations.py
"""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.optimize import brentq
from src.core import Discretization, uniform_space, uniform_time
from src.core.problem import Problem
from src.inverce.identify import identify_alpha, fit
from src.inverce.observation import FinalPointObservation
from src.verification.kardashevsky import ALPHAS, initial_profile, reference_value

OUT = Path('inverse_results/iteration_plots')
GRIDS = (50, 100, 200)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11})
    errors_fig, errors_axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    residual_fig, residual_axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    rows, summary = [], []
    for col, case in enumerate(('smooth', 'step')):
        for alpha in ALPHAS:
            data = reference_value(case, alpha, 4096)
            reference_difference = abs(data-reference_value(case, alpha, 8192))
            assert reference_difference < 1e-10
            final_errors = []
            for cells in GRIDS:
                problem = Problem(1., 1., alpha, 1., initial_profile(case), lambda t: 0., lambda t: 0.)
                disc = Discretization(uniform_space(1., cells), uniform_time(1., cells))
                obs = FinalPointObservation(cells//2)
                result = identify_alpha(problem, disc, obs, data, .05, .95, residual_tol=1e-11, max_iter=30)
                assert result.converged and abs(result.residual) <= 1e-11
                error = abs(result.alpha-alpha)
                assert error < .06
                final_errors.append(error)
                root_difference = None
                if cells == GRIDS[-1]:
                    root = brentq(lambda a: fit(problem, disc, obs, data, a), .01, .99, xtol=1e-12)
                    root_difference = abs(root-result.alpha)
                    assert root_difference < 1e-8
                summary.append(dict(case=case, alpha_true=alpha, cells=cells, steps=cells,
                                    alpha_found=result.alpha, alpha_error=error, residual=result.residual,
                                    n_solves=result.n_solves, status=result.stop_reason,
                                    reference_difference=reference_difference, brent_difference=root_difference))
                for j, item in enumerate(result.history):
                    rows.append(dict(case=case, alpha_true=alpha, cells=cells, iteration=j,
                                     alpha=item.alpha, alpha_error=abs(item.alpha-alpha),
                                     residual=item.residual, abs_residual=abs(item.residual)))
                if cells == GRIDS[-1]:
                    indices = np.arange(len(result.history))
                    errors_axes[col].semilogy(indices, [abs(r.alpha-alpha) for r in result.history], 'o-', label=fr'$\alpha_*={alpha:g}$')
                    residual_axes[col].semilogy(indices, [abs(r.residual) for r in result.history], 'o-', label=fr'$\alpha_*={alpha:g}$')
                    print(case, alpha, result.alpha, 'error:', error, 'evaluations:', result.n_solves, flush=True)
            assert final_errors[2] < final_errors[1] < final_errors[0]
        label = 'Гладкий начальный профиль' if case == 'smooth' else 'Ступенчатый начальный профиль'
        for ax, ylabel in ((errors_axes[col], r'$|\alpha^{(j)}-\alpha_*|$'),
                           (residual_axes[col], r'$|u_{\alpha^{(j)}}(0.5,1)-d|$')):
            ax.set(title=label, xlabel='Номер итерации j', ylabel=ylabel)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(which='both', alpha=.25)
            ax.legend(fontsize=9)
    errors_fig.suptitle('Обратная задача Кардашевского: ошибка порядка α (h=τ=1/200)')
    residual_fig.suptitle('Невязка наблюдения по итерациям (h=τ=1/200)')
    for name, fig in [('parameter_error', errors_fig), ('observation_residual', residual_fig)]:
        for ext in ('png', 'pdf'):
            fig.savefig(OUT/f'{name}.{ext}', dpi=180)
        plt.close(fig)
    for name, values in [('iterations', rows), ('summary', summary)]:
        with (OUT/f'{name}.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    (OUT/'parameters.json').write_text(json.dumps(dict(
        source_doi='10.1088/1742-6596/1715/1/012035',
        equation='Caputo D_t^alpha u = u_xx; x in (0,1); t in (0,1]; zero Dirichlet',
        initial_smooth='exp(-(x-0.5)^2); zero boundary nodes override incompatible corner values',
        initial_step='1 on closed [0.3,0.7], 0 elsewhere',
        observation='u(0.5,1), independent continuous series, 4096 modes, checked against 8192',
        alphas=ALPHAS, grids=GRIDS, plotted_grid=200, noise=0,
        iteration='j=0 and j=1 are initial guesses 0.05 and 0.95; j>=2 are secant updates',
        residual_tol=1e-11, max_iter=30,
        checks='reference difference <1e-10; all fits converge; parameter error decreases on grid refinement; fine-grid secant/Brent difference <1e-8',
        limitation='Own reproduction of article setup; not digitized article curves. Small observation residual does not eliminate discretization error in alpha.'), indent=2)+'\n')


if __name__ == '__main__':
    main()
