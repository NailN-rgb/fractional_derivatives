"""Воспроизводимые проверки спектральной модели Дирихле (s=beta/2).

Все функции возвращают измерения; критерии проверяются тестами и runner.
Вычислительные модули основного решателя не изменяются.
"""

from dataclasses import replace

import numpy as np
from scipy.linalg import fractional_matrix_power
from scipy.optimize import brentq
from scipy.special import erfcx

from ..core import Discretization, uniform_space, uniform_time
from ..core.problem import Problem
from ..forward.solver import solve
from ..inverce.identify import fit, identify_alpha
from ..inverce.observation import FinalPointObservation
from ..operators.spectral_diffusion1d import SpectralDiffusion1D
from .spatial_spectral import coefficient, mode, eigenvalue, model_problem

BETAS = (1.2, 1.5, 1.8, 2.0)


def disc(cells, steps, final):
    return Discretization(uniform_space(1, cells), uniform_time(final, steps))


def problem(k=1.0, alpha=1.0, beta=1.5, final=0.1, profile=None):
    return Problem(1.0, final, alpha, k,
                   profile if profile is not None else lambda c: np.sin(np.pi*c[0]),
                   lambda t: 0.0, lambda t: 0.0, beta=beta)


def observed_orders(errors):
    return np.log2(np.array(errors[:-1]) / errors[1:])


def operator_checks():
    rows = []
    for case, k in (("constant", 1.0), ("variable", coefficient)):
        for beta in BETAS:
            for cells in (32, 64, 128):
                grid = uniform_space(1, cells)
                op = SpectralDiffusion1D(grid, k, beta)
                positive = (op.eigenvectors * op.eigenvalues) @ op.eigenvectors.T
                relative_symmetry = np.linalg.norm(positive-positive.T, np.inf) / np.linalg.norm(positive, np.inf)
                resolvent = np.linalg.inv(np.eye(cells-1) + 0.01*positive)
                off = positive.copy()
                np.fill_diagonal(off, 0)
                for number in (1, 4, 9):
                    if case == "constant":
                        phi = np.sin(number*np.pi*grid.x)
                        lam = (number*np.pi)**2
                    else:
                        phi = mode(grid.coords, number)
                        lam = eigenvalue(number)
                    phi[[0, -1]] = 0
                    target = lam**(beta/2)
                    action_error = np.sqrt(grid.h)*np.linalg.norm(op.matvec(phi, 0)+target*phi)
                    rows.append(dict(case=case, beta=beta, cells=cells, mode=number,
                                     action_error=action_error,
                                     relative_eigen_error=abs(op.eigenvalues[number-1]/target-1),
                                     relative_symmetry=relative_symmetry,
                                     minimum_eigenvalue=float(np.linalg.eigvalsh(positive)[0]),
                                     maximum_offdiagonal=float(off.max()),
                                     minimum_row_sum=float(positive.sum(axis=1).min()),
                                     minimum_resolvent_entry=float(resolvent.min()),
                                     maximum_resolvent_row_sum=float(resolvent.sum(axis=1).max())))
    return rows


def convergence_checks():
    rows = []
    # Несколько непрерывных мод; временная ошибка устранена аналитически,
    # затем отдельно измеряется ошибка полного решателя при очень малом tau.
    numbers = np.array([1, 3, 9])
    amplitudes = np.array([1.0, 0.2, 0.1])
    final = 0.002
    for beta in (1.2, 1.5, 2.0):
        for cells in (32, 64, 128):
            grid = uniform_space(1, cells)
            phi = np.sin(np.outer(grid.x, numbers*np.pi))
            phi[[0,-1]] = 0
            exact = phi @ (amplitudes*np.exp(-(numbers*np.pi)**beta*final))
            op = SpectralDiffusion1D(grid, 1.0, beta)
            initial = phi @ amplitudes
            semidiscrete = np.zeros(grid.n_dof)
            semidiscrete[1:-1] = op.eigenvectors @ (
                np.exp(-op.eigenvalues*final)*(op.eigenvectors.T@initial[1:-1]))
            rows.append(dict(kind="space_exact_time", beta=beta, alpha=1.0, cells=cells,
                             steps=0, error=float(np.max(np.abs(semidiscrete-exact))),
                             auxiliary_error=0.0))
            profile = lambda c: np.sin(np.outer(c[0], numbers*np.pi)) @ amplitudes
            sol = solve(problem(beta=beta, final=final, profile=profile), disc(cells, 8192, final))
            # Известный спектр разностного лапласиана: независимый контроль
            # диагонализации и всех шагов неявного Эйлера.
            rates_h = (4/grid.h**2*np.sin(numbers*np.pi/(2*cells))**2)**(beta/2)
            discrete = phi @ (amplitudes*(1+final/8192*rates_h)**(-8192))
            rows.append(dict(kind="space_small_tau", beta=beta, alpha=1.0, cells=cells,
                             steps=8192, error=float(np.max(np.abs(sol.final()-exact))),
                             auxiliary_error=float(np.max(np.abs(sol.final()-discrete)))))
    for beta in (1.2, 1.5, 2.0):
        for cells in (32, 64, 128):
            grid = uniform_space(1, cells)
            phi = np.column_stack([mode(grid.coords, int(n)) for n in numbers])
            exact = phi @ (amplitudes*np.exp(-np.array([eigenvalue(int(n)) for n in numbers])**(beta/2)*final))
            op = SpectralDiffusion1D(grid, coefficient, beta)
            initial = phi @ amplitudes
            semidiscrete = np.zeros(grid.n_dof)
            semidiscrete[1:-1] = op.eigenvectors @ (
                np.exp(-op.eigenvalues*final)*(op.eigenvectors.T@initial[1:-1]))
            rows.append(dict(kind="space_variable_exact_time", beta=beta, alpha=1.0,
                             cells=cells, steps=0, error=float(np.max(np.abs(semidiscrete-exact))),
                             auxiliary_error=0.0))
    # Время: аналитическое гладкое u=t^2*phi при переменном коэффициенте.
    for alpha in (0.3, 0.5, 0.7, 1.0):
        p = model_problem(alpha, 1.5, final_time=1.0, manufactured=True)
        for steps in (20, 40, 80):
            d = disc(1280, steps, 1.0)
            sol = solve(p, d)
            rows.append(dict(kind="time_smooth_variable", beta=1.5, alpha=alpha,
                             cells=1280, steps=steps,
                             error=float(np.max(np.abs(sol.final()-mode(d.space.coords)))),
                             auxiliary_error=0.0))
    # Негладкое по t ML-затухание: не требуем порядок 2-alpha.
    for steps in (40, 80, 160):
        d = disc(320, steps, 0.1)
        p = model_problem(0.5, 1.5)
        exact = erfcx(eigenvalue()**0.75*np.sqrt(0.1))*mode(d.space.coords)
        rows.append(dict(kind="time_nonsmooth_variable", beta=1.5, alpha=0.5,
                         cells=320, steps=steps,
                         error=float(np.max(np.abs(solve(p,d).final()-exact))), auxiliary_error=0.0))
    # Нет аналитического спектра: совместное tau ~ h^2 сгущение и сравнение
    # на общих узлах. Оно не выдаётся за независимую оценку по пространству.
    solutions = []
    k = lambda c: 1 + 0.5*np.sin(np.pi*c[0])**2
    for cells in (20, 40, 80):
        solutions.append(solve(problem(k=k, final=0.02), disc(cells, cells**2, 0.02)).final())
    for i, cells in enumerate((20, 40)):
        rows.append(dict(kind="self_convergence", beta=1.5, alpha=1.0,
                         cells=cells, steps=cells**2,
                         error=float(np.max(np.abs(solutions[i]-solutions[i+1][::2]))),
                         auxiliary_error=0.0))
    return rows


def limit_checks():
    rows = []
    d = disc(40, 80, 0.1)
    for case, k in (("constant", 1.0), ("variable", coefficient)):
        p = problem(k=k)
        limit = solve(replace(p, beta=2.0), d).final()
        for epsilon in (0.1, 0.01, 0.001):
            value = solve(replace(p, beta=2-epsilon), d).final()
            rows.append(dict(case=case, kind="beta_to_two", delta=epsilon,
                             error=float(np.max(np.abs(value-limit)))))
        center = solve(p, d).final()
        for delta in (0.04, 0.02, 0.01):
            plus = solve(replace(p, beta=1.5+delta), d).final()
            minus = solve(replace(p, beta=1.5-delta), d).final()
            rows.append(dict(case=case, kind="beta_smooth_second_difference", delta=delta,
                             error=float(np.max(np.abs(plus-2*center+minus)))))
    return rows


def property_checks():
    rows, curves = [], []
    cases = (("constant",1.0), ("variable",coefficient),
             ("symmetric_variable",lambda c: 1+0.5*np.sin(np.pi*c[0])**2))
    # Компактный непрерывный профиль, симметричный относительно x=0.5.
    bump = lambda c: np.maximum(1-((c[0]-0.5)/0.125)**2, 0)**2
    d = disc(64, 128, 0.05)
    for case,k in cases:
        for alpha in (0.5, 1.0):
            for beta in BETAS:
                p = problem(k, alpha, beta, 0.05, bump)
                sol = solve(p,d)
                mass = d.space.h*sol.u.sum(axis=1)
                energy = d.space.h*(sol.u**2).sum(axis=1)
                maximum = sol.u.max(axis=1)
                op = SpectralDiffusion1D(d.space,k,beta)
                initial = bump(d.space.coords)
                generator = op.matvec(initial,0)
                far = (d.space.x>0)&(d.space.x<0.25)
                rows.append(dict(case=case,alpha=alpha,beta=beta,
                                 minimum=float(sol.u.min()),maximum=float(sol.u.max()),
                                 maximum_growth=float(np.diff(maximum).max()),
                                 mass_growth=float(np.diff(mass).max()),
                                 energy_growth=float(np.diff(energy).max()),
                                 mass_final_ratio=float(mass[-1]/mass[0]),
                                 symmetry_error=float(np.max(np.abs(sol.u-sol.u[:,::-1]))),
                                 first_layer_far_min=float(sol.u[1,far].min()),
                                 far_generator_min=float(generator[far].min()),
                                 far_generator_max=float(generator[far].max())))
                if alpha == 1 and beta == 1.5:
                    for j,t in enumerate(d.time.t):
                        curves.append(dict(case=case,kind="evolution",coordinate=float(t),
                                           mass=float(mass[j]/mass[0]),energy=float(energy[j]/energy[0]),
                                           initial=0.0,value=0.0,generator=0.0))
                    for i,x in enumerate(d.space.x):
                        curves.append(dict(case=case,kind="first_layer",coordinate=float(x),
                                           mass=0.0,energy=0.0,initial=float(initial[i]),
                                           value=float(sol.u[1,i]),generator=float(generator[i])))
    return rows,curves


def independent_checks():
    rows=[]
    for case,k in (("constant",1.0),("variable",coefficient)):
        grid=uniform_space(1,16)
        faces=(grid.x[:-1]+grid.x[1:])/2
        weights=np.ones_like(faces) if case=="constant" else (1+faces)**2
        gradient=np.diff(np.eye(grid.n_dof)[:,1:-1],axis=0)/grid.h
        base=gradient.T@np.diag(weights)@gradient
        for beta in BETAS:
            op=SpectralDiffusion1D(grid,k,beta)
            actual=(op.eigenvectors*op.eigenvalues)@op.eigenvectors.T
            independent=fractional_matrix_power(base,beta/2)
            rows.append(dict(case=case,beta=beta,
                             relative_matrix_error=float(np.linalg.norm(actual-independent,np.inf)/np.linalg.norm(independent,np.inf))))
    return rows


def inverse_checks():
    rows=[]
    for case in ("constant","variable"):
        p=problem(alpha=0.5) if case=="constant" else model_problem(0.5,1.5)
        data_fine=solve(p,disc(160,640,0.1)).final()[80]
        exact=(erfcx(np.pi**1.5*np.sqrt(.1)) if case=="constant" else
               erfcx(eigenvalue()**.75*np.sqrt(.1))*mode((np.array([.5]),))[0])
        coarse=disc(40,80,.1)
        data_same=solve(p,coarse).final()[20]
        runs=[("same_grid",40,80,0.0,data_same)]
        for kind,data in (("fine_grid",data_fine),("analytic",exact)):
            for cells,steps in ((20,40),(40,80),(80,160)):
                runs.append((kind,cells,steps,0.0,data))
            for noise in (-.05,-.01,.01,.05):
                runs.append((kind,40,80,noise,data*(1+noise)))
        for kind,cells,steps,noise,data in runs:
            d=disc(cells,steps,.1)
            obs=FinalPointObservation(cells//2)
            estimate=identify_alpha(p,d,obs,data,.4,.6,residual_tol=1e-11,max_iter=30)
            root=brentq(lambda a:fit(p,d,obs,data,a),.1,.9,xtol=1e-12)
            rows.append(dict(case=case,data_kind=kind,cells=cells,steps=steps,
                             relative_noise=noise,true_alpha=.5,estimated_alpha=estimate.alpha,
                             parameter_error=abs(estimate.alpha-.5),residual=estimate.residual,
                             converged=estimate.converged,stop_reason=estimate.stop_reason,
                             independent_root_difference=abs(root-estimate.alpha)))
    return rows


def check_results(tables):
    """Регрессионные критерии конкретных моделей, не общие теоремы."""
    for row in tables["operator"]:
        assert row["relative_symmetry"]<1e-12, row
        assert row["minimum_eigenvalue"]>0, row
        assert row["maximum_offdiagonal"]<1e-9, row
        assert row["minimum_row_sum"]>-1e-9, row
        assert row["minimum_resolvent_entry"]>=-1e-12, row
        assert row["maximum_resolvent_row_sum"]<=1+1e-12, row
    for case in ("constant","variable"):
        for beta in BETAS:
            for number in (1,4,9):
                group=[r for r in tables["operator"] if r["case"]==case and r["beta"]==beta and r["mode"]==number]
                assert np.all(observed_orders([r["relative_eigen_error"] for r in group])>1.7),group
                assert group[-1]["action_error"]<group[0]["action_error"],group
    conv=tables["convergence"]
    for kind in ("space_exact_time","space_small_tau","space_variable_exact_time"):
        for beta in (1.2,1.5,2.0):
            group=[r for r in conv if r["kind"]==kind and r["beta"]==beta]
            orders=observed_orders([r["error"] for r in group])
            assert np.all((orders>1.8)&(orders<2.2)),(group,orders)
            assert max(r["auxiliary_error"] for r in group)<1e-10,group
    for alpha in (.3,.5,.7,1.):
        group=[r for r in conv if r["kind"]=="time_smooth_variable" and r["alpha"]==alpha]
        order=observed_orders([r["error"] for r in group])
        target=1 if alpha==1 else 2-alpha
        assert np.all(np.abs(order-target)<.12),(group,order)
    group=[r for r in conv if r["kind"]=="time_nonsmooth_variable"]
    assert np.all(observed_orders([r["error"] for r in group])>0),group
    group=[r for r in conv if r["kind"]=="self_convergence"]
    assert 1.7<observed_orders([r["error"] for r in group])[0]<2.3,group
    for case in ("constant","variable"):
        for kind in ("beta_to_two","beta_smooth_second_difference"):
            errors=[r["error"] for r in tables["limits"] if r["case"]==case and r["kind"]==kind]
            assert errors[2]<errors[1]<errors[0],errors
            if kind=="beta_smooth_second_difference":
                assert np.all(np.abs(observed_orders(errors)-2)<.1),errors
    for r in tables["properties"]:
        assert r["minimum"]>=-1e-12 and r["maximum"]<=1+1e-12,r
        assert max(r["mass_growth"],r["energy_growth"],r["maximum_growth"])<1e-12,r
        assert 0<r["mass_final_ratio"]<1,r
        if r["case"]!="variable":
            assert r["symmetry_error"]<1e-11,r
        if r["beta"]<2:
            assert r["far_generator_min"]>0 and r["first_layer_far_min"]>0,r
        else:
            assert abs(r["far_generator_min"])+abs(r["far_generator_max"])<1e-9,r
    assert max(r["relative_matrix_error"] for r in tables["independent"])<1e-11
    for r in tables["inverse"]:
        assert r["converged"] and abs(r["residual"])<=1e-11,r
        assert r["independent_root_difference"]<1e-8,r
        if r["data_kind"]=="same_grid":
            assert r["parameter_error"]<1e-8,r
    for case in ("constant","variable"):
        for kind in ("fine_grid","analytic"):
            errors=[r["parameter_error"] for r in tables["inverse"] if r["case"]==case and r["data_kind"]==kind and r["relative_noise"]==0]
            assert errors[2]<errors[1]<errors[0] and errors[-1]<.003,errors
