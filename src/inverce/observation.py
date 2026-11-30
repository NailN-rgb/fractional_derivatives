from dataclasses import dataclass
from numbers import Integral

import numpy as np

from src.forward.solution import Solution
from src.types import Array


@dataclass(frozen=True, slots=True)
class FinalPointObservation:
    """Значение на последнем слое во внутреннем узле одномерной сетки.

    Индекс относится к полной сетке, включая оба граничных узла.
    """

    node_index: int

    def __post_init__(self) -> None:
        if isinstance(self.node_index, bool) or not isinstance(
            self.node_index, Integral
        ):
            raise TypeError("node_index должен быть целым индексом узла")
        if self.node_index < 1:
            raise ValueError("точка наблюдения должна быть внутренним узлом")

    def __call__(self, sol: Solution) -> float:
        if not self.node_index < sol.space.n_dof - 1:
            raise ValueError("точка наблюдения должна быть внутренним узлом")
        return float(sol.final()[self.node_index])


@dataclass(frozen=True, slots=True)
class PointHistory:
    """Store the history of a point in time."""

    x_history: Array

    def push_observation(self, x: float) -> None:
        self.x_history = np.append(self.x_history, x)

    def get_last_observation(self) -> float:
        return self.x_history[-1]
