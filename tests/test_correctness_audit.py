"""Регрессия расширенного аудита: все критерии и сетки заданы в модуле."""

from src.verification.correctness_audit import (
    operator_checks, convergence_checks, limit_checks, property_checks,
    independent_checks, inverse_checks, check_results,
)


def test_spectral_correctness_audit():
    properties, _ = property_checks()
    tables = {
        "operator": operator_checks(),
        "convergence": convergence_checks(),
        "limits": limit_checks(),
        "properties": properties,
        "independent": independent_checks(),
        "inverse": inverse_checks(),
    }
    check_results(tables)
