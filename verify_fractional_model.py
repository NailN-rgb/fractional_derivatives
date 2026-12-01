"""Расширенная проверка спектральной модели; результаты в verification_results/.

OPENBLAS_NUM_THREADS=1 .venv/bin/python verify_fractional_model.py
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

from src.verification.correctness_audit import (
    operator_checks, convergence_checks, limit_checks, property_checks,
    independent_checks, inverse_checks, check_results, observed_orders,
)


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    tables={}
    for name, function in (("operator",operator_checks),("convergence",convergence_checks),
                           ("limits",limit_checks),("properties",property_checks),
                           ("independent",independent_checks),("inverse",inverse_checks)):
        print(f"Проверка: {name}",flush=True)
        result=function()
        if name=="properties":
            result,curves=result
        tables[name]=result
        with (output/f"{name}.csv").open("w",newline="") as file:
            writer=csv.DictWriter(file,fieldnames=list(result[0]))
            writer.writeheader()
            writer.writerows(result)
    with (output/"property_curves.csv").open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(curves[0]))
        writer.writeheader()
        writer.writerows(curves)
    check_results(tables)
    orders=[]
    for kind in dict.fromkeys(r["kind"] for r in tables["convergence"]):
        selected=[r for r in tables["convergence"] if r["kind"]==kind]
        for alpha,beta in dict.fromkeys((r["alpha"],r["beta"]) for r in selected):
            group=[r for r in selected if r["alpha"]==alpha and r["beta"]==beta]
            values=observed_orders([r["error"] for r in group]).tolist()
            print(kind,alpha,beta,values)
            orders.append(dict(kind=kind,alpha=alpha,beta=beta,orders=values))
    metadata=dict(model="spectral Dirichlet A_k^(beta/2), k inside power",s_range="(0.5,1]",
                  checks="all passed",orders=orders,
                  unsupported=["periodic domain","integral Riesz operator","whole line",
                               "s -> 0 (outside supported range)","inverse beta identification"],
                  versions={name:version(name) for name in ("numpy","scipy","pymittagleffler","matplotlib")})
    (output/"summary.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+"\n")

    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10})
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),constrained_layout=True)
    for case,label in (("constant","k=1"),("variable",r"$k=(1+x)^2$"),
                       ("symmetric_variable",r"$k=1+0.5\sin^2(\pi x)$")):
        evolution=[r for r in curves if r["case"]==case and r["kind"]=="evolution"]
        first=[r for r in curves if r["case"]==case and r["kind"]=="first_layer"]
        axes[0].plot([r["coordinate"] for r in evolution],[r["mass"] for r in evolution],label=label)
        axes[1].plot([r["coordinate"] for r in evolution],[r["energy"] for r in evolution],label=label)
        axes[2].semilogy([r["coordinate"] for r in first][1:-1],[r["value"] for r in first][1:-1],label=label)
    axes[0].set(title="Масса при поглощающих границах",xlabel="t",ylabel="M(t)/M(0)")
    axes[1].set(title="Убывание энергии",xlabel="t",ylabel="E(t)/E(0)")
    axes[2].axvspan(.375,.625,color="grey",alpha=.15,label="Носитель начальных данных")
    axes[2].set(title="Первый слой: ненулевой отклик вне носителя",xlabel="x",ylabel=r"$u(x,\tau)$")
    for ax in axes:
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle(r"Спектральная модель Дирихле: $\alpha=1$, $\beta=1.5$, N=64, M=128, T=0.05")
    fig.savefig(output/"properties.png",dpi=170)
    fig.savefig(output/"properties.pdf")
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.6),constrained_layout=True)
    for kind,label in (("space_exact_time","k=1"),("space_variable_exact_time",r"$k=(1+x)^2$")):
        group=[r for r in tables["convergence"] if r["kind"]==kind and r["beta"]==1.5]
        h=1/np.array([r["cells"] for r in group],dtype=float)
        errors=np.array([r["error"] for r in group])
        axes[0].loglog(h,errors,"o-",label=label)
    axes[0].loglog(h,errors[-1]*(h/h[-1])**2,"k--",label=r"Ориентир $h^2$")
    for alpha in (.3,.5,.7,1.):
        group=[r for r in tables["convergence"] if r["kind"]=="time_smooth_variable" and r["alpha"]==alpha]
        tau=1/np.array([r["steps"] for r in group],dtype=float)
        errors=np.array([r["error"] for r in group])
        line,=axes[1].loglog(tau,errors,"o-",label=fr"$\alpha={alpha:g}$")
        target=1 if alpha==1 else 2-alpha
        axes[1].loglog(tau,errors[-1]*(tau/tau[-1])**target,"--",color=line.get_color(),alpha=.6)
    axes[0].set(title="Пространство: время решено точно",xlabel="h",ylabel="Максимальная ошибка")
    axes[1].set(title="Время: гладкое решение, N=1280",xlabel=r"$\tau$",ylabel="Максимальная ошибка")
    for ax in axes:
        ax.grid(alpha=.2,which="both");ax.legend()
    fig.suptitle(r"Раздельная сходимость · $\beta=1.5$ · пунктир — теоретические ориентиры")
    fig.savefig(output/"convergence.png",dpi=170)
    fig.savefig(output/"convergence.pdf")
    plt.close(fig)
    print("Все критерии выполнены.")
    return tables


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("verification_results/spectral_audit"))
    run(parser.parse_args().output)
