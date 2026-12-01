from dataclasses import dataclass
from math import isfinite
from ..types import CoeffLike, SpaceFn, SpaceTimeFn, TimeFn

@dataclass(frozen=True, slots=True)
class Problem:
    length: float
    final_time: float
    alpha: float
    diffusion: CoeffLike
    u0: SpaceFn
    bc_left: TimeFn
    bc_right: TimeFn
    source: SpaceTimeFn | None = None
    beta: float = 2.0

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError(f"alpha должна лежать в (0, 1], получено {self.alpha}")
        if self.length <= 0 or self.final_time <= 0:
            raise ValueError("length и final_time должны быть положительны")
        if not isfinite(self.beta) or not 1.0 < self.beta <= 2.0:
            raise ValueError("beta должна лежать в (1, 2]")
        if not callable(self.diffusion) and (
            not isfinite(self.diffusion) or self.diffusion <= 0
        ):
            raise ValueError("коэффициент диффузии должен быть конечным и положительным")

    @property
    def is_classical(self) -> bool:
        return self.alpha == 1.0
