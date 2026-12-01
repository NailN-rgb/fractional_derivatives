from dataclasses import dataclass

from ..protocols import TimeMemory
from ..core.discretization import Discretization
from ..core.problem import Problem
from ..memory.classical import ClassicalMemory
from ..memory.l1_direct import L1Direct
from ..protocols import Stepper
from ..steppers.explicit import ExplicitStepper
from ..steppers.implicit import ImplicitStepper
from .spatial_builders import get_spatial_builder
from .stability import check_explicit

_QUADRATIC_LIMIT = 5e8

@dataclass(frozen=True, slots=True)
class Assembled:
    stepper: Stepper
    memory: TimeMemory

def _build_memory(problem: Problem, disc: Discretization):
    kind = disc.memory
    if kind == "auto":
        kind = "classical" if problem.is_classical else "l1_direct"

    if kind == "classical":
        if not problem.is_classical:
            raise ValueError("ClassicalMemory применима только при alpha = 1")
        return ClassicalMemory(disc.time, disc.space.n_dof)

    if kind == "l1_direct":
        cells = (disc.time.n_steps + 1) * disc.space.n_dof
        if cells > _QUADRATIC_LIMIT:
            raise ValueError(
                f"L1Direct требует {cells * 8 / 2**30:.1f} ГБ истории. "
                f"Уменьшите сетку или дождитесь SOEMemory."
            )
        return L1Direct(disc.time, disc.space.n_dof, problem.alpha)

    raise ValueError(f"неизвестное ядро памяти: {kind}")


def assemble(problem: Problem, disc: Discretization) -> Assembled:
    """Собрать шагатель: пространственная часть берётся из сборщика модели.

    Модель выбирается полем problem.space_model ("spectral" или "caputo",
    см. forward.spatial_builders); память и шагатели общие для всех моделей.
    """
    parts = get_spatial_builder(problem.space_model)(problem, disc)
    memory = _build_memory(problem, disc)

    common = dict(memory=memory, operator=parts.operator, space=disc.space,
                  time=disc.time, bc_left=problem.bc_left,
                  bc_right=problem.bc_right, source=problem.source)

    if disc.stepper == "explicit":
        if not parts.supports_explicit:
            raise ValueError(
                f"модель '{problem.space_model}' с этими параметрами "
                f"не поддерживает явную схему"
            )
        if disc.check_stability:
            check_explicit(problem, disc)
        return Assembled(ExplicitStepper(**common), memory=memory)

    if disc.stepper == "implicit":
        return Assembled(ImplicitStepper(solver=parts.solver(), **common), memory=memory)

    raise ValueError(f"неизвестный степпер: {disc.stepper}")
