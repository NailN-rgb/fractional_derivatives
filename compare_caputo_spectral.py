"""Сравнение оператора с потоком Капуто с текущей спектральной реализацией.

Результаты: comparison_results/caputo_vs_spectral/ (CSV, JSON, PNG/PDF, README).
  A. beta = 2: обе модели совпадают с классической; проверяется совпадение
     решений с текущими путями SpectralDiffusion1D (k(x), нулевые границы)
     и Laplace1D/Thomas (скалярный k, ненулевые границы).
  B. beta < 2: это разные операторы; измеряется отличие решений одной и той же
     задачи и его стремление к нулю при beta -> 2. Это не проверка точности.
  C. Сходимость схемы Капуто на точном решении с ненулевыми границами.
"""

import csv
import json
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.core import Discretization, uniform_space, uniform_time
from src.forward.solver import solve
from src.verification.caputo_flux import CaputoFluxMMS
from src.verification.spatial_spectral import model_problem

OUT = Path("comparison_results/caputo_vs_spectral")


def rel_l2(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def part_a():
    rows = []
    for alpha in [0.5, 1.0]:
        p = model_problem(alpha=alpha, beta=2.0)
        d = Discretization(uniform_space(1.0, 100), uniform_time(p.final_time, 100))
        ref = solve(p, d).u
        new = solve(replace(p, space_model="caputo", skew=0.3), d).u
        rows.append(dict(case="k=(1+x)^2, нулевые ГУ, путь SpectralDiffusion1D",
                         alpha=alpha, max_abs_diff=float(np.abs(new - ref).max()),
                         max_abs_u=float(np.abs(ref).max())))
        q = replace(CaputoFluxMMS(beta=2.0, alpha=alpha).problem(), diffusion=1.7,
                    source=lambda c, t: np.sin(3 * c[0]) * (1 + t),
                    bc_left=lambda t: 1 + t, bc_right=lambda t: 3 - t)
        d = Discretization(uniform_space(1.0, 100), uniform_time(q.final_time, 100))
        ref = solve(replace(q, space_model="spectral"), d).u
        new = solve(q, d).u
        rows.append(dict(case="k=1.7, ГУ u(0)=1+t, u(1)=3-t, путь Laplace1D/Thomas",
                         alpha=alpha, max_abs_diff=float(np.abs(new - ref).max()),
                         max_abs_u=float(np.abs(ref).max())))
    return rows


def part_b(cells=200, steps=200, alpha=0.5):
    betas = [2.0, 1.99, 1.95, 1.9, 1.8, 1.6, 1.5, 1.4, 1.2]
    rows, profiles = [], {}
    for beta in betas:
        p = model_problem(alpha=alpha, beta=beta)
        d = Discretization(uniform_space(1.0, cells), uniform_time(p.final_time, steps))
        spec = solve(p, d).final()
        cap = solve(replace(p, space_model="caputo", skew=0.5), d).final()
        cap3 = solve(replace(p, space_model="caputo", skew=0.3), d).final()
        rows.append(dict(beta=beta, rel_l2_p05=rel_l2(cap, spec), rel_l2_p03=rel_l2(cap3, spec),
                         max_spectral=float(spec.max()), max_caputo_p05=float(cap.max()),
                         argmax_spectral=float(d.space.x[spec.argmax()]),
                         argmax_caputo_p03=float(d.space.x[cap3.argmax()])))
        profiles[beta] = (d.space.x, spec, cap, cap3)
    return rows, profiles


def part_c():
    rows = []
    for beta in [1.2, 1.5, 1.8, 2.0]:
        for skew in [0.5, 0.3]:
            mms = CaputoFluxMMS(beta=beta, skew=skew, alpha=0.6)
            prev = None
            for n in [32, 64, 128, 256, 512]:
                d = Discretization(uniform_space(1.0, n), uniform_time(mms.final_time, 4))
                err = float(np.abs(solve(mms.problem(), d).u[-1]
                                   - mms.exact((d.space.x,), mms.final_time)).max())
                rows.append(dict(beta=beta, skew=skew, cells=n, h=1 / n, max_error=err,
                                 order="" if prev is None else round(float(np.log2(prev / err)), 3)))
                prev = err
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=150)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def plots(b_rows, profiles, c_rows):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, beta in zip(axes, [1.5, 1.2]):
        x, spec, cap, cap3 = profiles[beta]
        ax.plot(x, spec, "k-", label="спектральная $A_k^{\\beta/2}$")
        ax.plot(x, cap, "C0--", label="Капуто, $p=0.5$")
        ax.plot(x, cap3, "C3:", label="Капуто, $p=0.3$")
        ax.set_title(f"$\\beta={beta}$, $\\alpha=0.5$, $t=T=0.1$")
        ax.set_xlabel("$x$")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("$u(x,T)$")
    axes[0].legend(fontsize=8)
    save(fig, "profiles_spectral_vs_caputo")

    fig, ax = plt.subplots(figsize=(5, 3.8))
    rb = [r for r in b_rows if r["beta"] < 2]
    ax.loglog([2 - r["beta"] for r in rb], [r["rel_l2_p05"] for r in rb], "o-", label="$p=0.5$")
    ax.loglog([2 - r["beta"] for r in rb], [r["rel_l2_p03"] for r in rb], "s--", label="$p=0.3$")
    ax.set_xlabel("$2-\\beta$")
    ax.set_ylabel("$\\|u_C-u_S\\|_2/\\|u_S\\|_2$")
    ax.set_title("Отличие моделей при $\\beta\\to2$")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    save(fig, "model_difference_vs_beta")

    fig, ax = plt.subplots(figsize=(5.5, 4))
    for beta in [1.2, 1.5, 1.8, 2.0]:
        for skew, style in [(0.5, "o-"), (0.3, "s--")]:
            r = [c for c in c_rows if c["beta"] == beta and c["skew"] == skew]
            ax.loglog([c["h"] for c in r], [c["max_error"] for c in r], style,
                      label=f"$\\beta={beta}$, $p={skew}$")
    h = np.array([1 / 32, 1 / 512])
    ax.loglog(h, 2.0 * h**2, "k:", label="$O(h^2)$")
    ax.set_xlabel("$h$")
    ax.set_ylabel("$\\max_i|u_i-u(x_i,T)|$")
    ax.set_title("Капуто: ненулевые ГУ, точное решение")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, ncol=2)
    save(fig, "caputo_convergence")

    mms = CaputoFluxMMS(beta=1.5, alpha=0.6, skew=0.3)
    d = Discretization(uniform_space(1.0, 32), uniform_time(mms.final_time, 10))
    sol = solve(mms.problem(), d)
    xf = np.linspace(0, 1, 400)
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for n, color in zip([0, 5, 10], ["C0", "C1", "C2"]):
        t = float(d.time.t[n])
        ax.plot(xf, mms.exact((xf,), t), "-", color=color, lw=1, label=f"точное, $t={t:.2f}$")
        ax.plot(d.space.x, sol.u[n], "o", color=color, ms=3)
    ax.set_title("Капуто, $\\beta=1.5$, $p=0.3$: $u(0,t)=1+t$, $u(1,t)=3(1+t)$")
    ax.set_xlabel("$x$")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    save(fig, "caputo_nonzero_bc")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    a_rows = part_a()
    b_rows, profiles = part_b()
    c_rows = part_c()
    write_csv(OUT / "beta2_equivalence.csv", a_rows)
    write_csv(OUT / "model_difference.csv", b_rows)
    write_csv(OUT / "caputo_convergence.csv", c_rows)
    plots(b_rows, profiles, c_rows)
    meta = dict(
        part_a=dict(cells=100, steps=100, final_time=0.1, skew_caputo=0.3),
        part_b=dict(problem="model_problem: k=(1+x)^2, u0=первая мода, f=0, нулевые ГУ",
                    alpha=0.5, final_time=0.1, cells=200, steps=200),
        part_c=dict(solution="u=(1+t)X(x), X=1+9x^2-10x^3+3x^4", k="1+x^2/2",
                    alpha=0.6, final_time=0.5, steps=4, note="L1 точна для линейной по t функции"),
    )
    (OUT / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    for r in a_rows:
        print(f"A  alpha={r['alpha']}  {r['case']}: max|diff|={r['max_abs_diff']:.2e}")
    for r in b_rows:
        print(f"B  beta={r['beta']:<5} rel_l2(p=.5)={r['rel_l2_p05']:.3e} rel_l2(p=.3)={r['rel_l2_p03']:.3e}"
              f"  argmax S={r['argmax_spectral']:.3f} C(.3)={r['argmax_caputo_p03']:.3f}")
    for r in c_rows:
        print(f"C  beta={r['beta']} p={r['skew']} N={r['cells']:4d} err={r['max_error']:.3e} order={r['order']}")


if __name__ == "__main__":
    main()
