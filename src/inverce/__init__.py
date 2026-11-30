"""Восстановление порядка производной по скалярному наблюдению.

Историческое имя пакета сохранено для совместимости.
"""

from .identify import AlphaEstimate, AlphaIteration, fit, identify_alpha
from .observation import FinalPointObservation

__all__ = [
    "AlphaEstimate",
    "AlphaIteration",
    "FinalPointObservation",
    "fit",
    "identify_alpha",
]
