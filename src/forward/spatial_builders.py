"""Сборщики пространственного оператора: взаимозаменяемые модели.

Сборщик по задаче и дискретизации возвращает пространственный оператор,
совместимый с ним решатель сдвинутой системы (I - cG)u = rhs и признак
допустимости явной схемы. Память по времени и шагатели от выбора сборщика
не зависят (см. forward.assembler).

Выбор задаётся полем Problem.space_model:
    "spectral" -- -A_k^(beta/2), A_k = -d/dx(k d/dx), нулевые условия Дирихле
                  при beta < 2 или k(x); при beta = 2 и скалярном k --
                  классический Laplace1D/Thomas с ненулевыми границами;
    "caputo"   -- d/dx( k [p D_{0+}^(beta-1) - (1-p) D_{L-}^(beta-1)] u ),
                  произвольные условия Дирихле.
Новые модели добавляются через register_spatial_builder без изменения
сборки шагателя.
"""

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from ..core.discretization import Discretization
from ..core.problem import Problem
from ..operators.caputo_flux1d import CaputoFluxDiffusion1D
from ..operators.laplace1d import Laplace1D
from ..operators.spectral_diffusion1d import SpectralDiffusion1D
from ..protocols import ShiftedSolver, SpatialOperator
from ..solvers.dense_lu_solver import DenseLUSolver
from ..solvers.spectral_solver import SpectralSolver
from ..solvers.thomas_solver import ThomasSolver


@dataclass(frozen=True, slots=True)
class SpatialParts:
    operator: SpatialOperator
    solver_factory: Callable[[Any], ShiftedSolver]
    supports_explicit: bool = False

    def solver(self) -> ShiftedSolver:
        return self.solver_factory(self.operator)


SpatialBuilder = Callable[[Problem, Discretization], SpatialParts]


def check_grid_covers_problem(problem: Problem, disc: Discretization) -> None:
    if (disc.time.n_steps < 1 or disc.space.n_dof < 3
            or not np.allclose(disc.space.x[[0, -1]], [0, problem.length],
                               rtol=1e-12, atol=0)
            or not np.allclose(disc.time.t[[0, -1]], [0, problem.final_time],
                               rtol=1e-12, atol=0)):
        raise ValueError("сетка должна покрывать область задачи и иметь внутренние узлы")


def build_spectral(problem: Problem, disc: Discretization) -> SpatialParts:
    """Согласованная спектральная модель (прежнее поведение проекта)."""
    if problem.beta == 2.0 and not callable(problem.diffusion):
        return SpatialParts(Laplace1D(disc.space, problem.diffusion), ThomasSolver,
                            supports_explicit=True)
    if disc.stepper != "implicit":
        raise ValueError("для спектрального оператора требуется неявная схема")
    for t in disc.time.t:
        if problem.bc_left(float(t)) != 0 or problem.bc_right(float(t)) != 0:
            raise ValueError("спектральный оператор требует нулевые условия Дирихле")
    check_grid_covers_problem(problem, disc)
    operator = SpectralDiffusion1D(disc.space, problem.diffusion, problem.beta)
    return SpatialParts(operator, SpectralSolver)


def build_caputo(problem: Problem, disc: Discretization) -> SpatialParts:
    """Консервативная модель с потоком Капуто, произвольные условия Дирихле."""
    if disc.stepper != "implicit":
        raise ValueError("для оператора с потоком Капуто требуется неявная схема")
    check_grid_covers_problem(problem, disc)
    operator = CaputoFluxDiffusion1D(disc.space, problem.diffusion,
                                     problem.beta, problem.skew)
    return SpatialParts(operator, DenseLUSolver)


_BUILDERS: dict[str, SpatialBuilder] = {
    "spectral": build_spectral,
    "caputo": build_caputo,
}


def available_spatial_models() -> tuple[str, ...]:
    return tuple(_BUILDERS)


def register_spatial_builder(name: str, builder: SpatialBuilder,
                             replace: bool = False) -> None:
    if not name or not callable(builder):
        raise ValueError("нужны непустое имя и вызываемый сборщик")
    if name in _BUILDERS and not replace:
        raise ValueError(f"сборщик '{name}' уже зарегистрирован")
    _BUILDERS[name] = builder


def get_spatial_builder(name: str) -> SpatialBuilder:
    try:
        return _BUILDERS[name]
    except KeyError:
        raise ValueError(
            f"неизвестная пространственная модель '{name}'; "
            f"доступны: {', '.join(_BUILDERS)}"
        ) from None
