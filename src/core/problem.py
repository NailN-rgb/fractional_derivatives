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
    # Сборщик пространственного оператора (forward.spatial_builders):
    # "spectral": -A_k^(beta/2); "caputo": d/dx(k [p D_{0+}^(beta-1) - (1-p) D_{L-}^(beta-1)])
    space_model: str = "spectral"
    skew: float = 0.5

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError(f"alpha должна лежать в (0, 1], получено {self.alpha}")
        if self.length <= 0 or self.final_time <= 0:
            raise ValueError("length и final_time должны быть положительны")
        if not isfinite(self.beta) or not 1.0 < self.beta <= 2.0:
            raise ValueError("beta должна лежать в (1, 2]")
        if not isinstance(self.space_model, str) or not self.space_model:
            raise ValueError("space_model должна быть непустой строкой")
        if not isfinite(self.skew) or not 0.0 <= self.skew <= 1.0:
            raise ValueError("параметр асимметрии skew должен лежать в [0, 1]")
        if not callable(self.diffusion) and (
            not isfinite(self.diffusion) or self.diffusion <= 0
        ):
            raise ValueError("коэффициент диффузии должен быть конечным и положительным")

    @property
    def is_classical(self) -> bool:
        return self.alpha == 1.0
