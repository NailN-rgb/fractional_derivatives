"""Переключение сборщиков пространственного оператора через Problem.space_model."""

from dataclasses import replace

import numpy as np
import pytest

from src.core import Discretization, uniform_space, uniform_time
from src.forward import spatial_builders as sb
from src.forward.assembler import assemble
from src.forward.solver import solve
from src.operators.caputo_flux1d import CaputoFluxDiffusion1D
from src.operators.laplace1d import Laplace1D
from src.operators.spectral_diffusion1d import SpectralDiffusion1D
from src.solvers.dense_lu_solver import DenseLUSolver
from src.solvers.spectral_solver import SpectralSolver
from src.solvers.thomas_solver import ThomasSolver
from src.verification.caputo_flux import CaputoFluxMMS
from src.verification.spatial_spectral import model_problem


def disc(problem, cells=20, steps=10, stepper="implicit"):
    return Discretization(uniform_space(problem.length, cells),
                          uniform_time(problem.final_time, steps), stepper=stepper)


def test_default_model_and_registry():
    assert model_problem().space_model == "spectral"
    assert set(sb.available_spatial_models()) >= {"spectral", "caputo"}


@pytest.mark.parametrize("model, beta, diffusion, op_type, solver_type", [
    ("spectral", 2.0, 1.0, Laplace1D, ThomasSolver),
    ("spectral", 1.5, 1.0, SpectralDiffusion1D, SpectralSolver),
    ("spectral", 2.0, lambda c: 1 + c[0], SpectralDiffusion1D, SpectralSolver),
    ("caputo", 1.5, 1.0, CaputoFluxDiffusion1D, DenseLUSolver),
    ("caputo", 2.0, 1.0, CaputoFluxDiffusion1D, DenseLUSolver),
])
def test_switch_selects_operator_and_solver(model, beta, diffusion, op_type, solver_type):
    p = replace(model_problem(beta=beta), diffusion=diffusion, space_model=model)
    stepper = assemble(p, disc(p)).stepper
    assert type(stepper.op) is op_type
    assert type(stepper.solver) is solver_type


def test_switching_same_problem():
    """Одна задача: при beta=2 модели совпадают, при beta<2 различаются."""
    for beta, same in [(2.0, True), (1.5, False)]:
        p = model_problem(alpha=0.5, beta=beta)
        d = disc(p, cells=40, steps=20)
        u_s = solve(p, d).final()
        u_c = solve(replace(p, space_model="caputo"), d).final()
        diff = np.abs(u_s - u_c).max() / np.abs(u_s).max()
        assert (diff < 1e-11) if same else (diff > 1e-2)


def test_nonzero_boundary_values_only_in_caputo():
    p = CaputoFluxMMS(beta=1.5).problem()
    d = disc(p)
    assert np.isfinite(solve(p, d).final()).all()
    with pytest.raises(ValueError, match="нулевые условия Дирихле"):
        solve(replace(p, space_model="spectral"), d)


def test_explicit_scheme_support_depends_on_builder():
    p = replace(model_problem(beta=2.0), diffusion=1.0, final_time=0.01)
    d = disc(p, cells=10, steps=200, stepper="explicit")
    assert np.isfinite(solve(p, d).final()).all()          # Laplace1D
    for q in [replace(p, beta=1.5), replace(p, space_model="caputo")]:
        with pytest.raises(ValueError, match="неявная схема"):
            solve(q, d)


def test_unknown_model_lists_available():
    p = replace(model_problem(), space_model="riesz")
    with pytest.raises(ValueError, match="доступны: spectral, caputo"):
        assemble(p, disc(p))


def test_register_custom_builder(monkeypatch):
    monkeypatch.setattr(sb, "_BUILDERS", dict(sb._BUILDERS))
    calls = []

    def builder(problem, discretization):
        calls.append(problem.space_model)
        return sb.build_caputo(problem, discretization)

    sb.register_spatial_builder("my_caputo", builder)
    with pytest.raises(ValueError, match="уже зарегистрирован"):
        sb.register_spatial_builder("my_caputo", builder)
    p = replace(model_problem(beta=1.5), space_model="my_caputo")
    d = disc(p)
    ref = solve(replace(p, space_model="caputo"), d).final()
    np.testing.assert_array_equal(solve(p, d).final(), ref)
    assert calls == ["my_caputo"]
