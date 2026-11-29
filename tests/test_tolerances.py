"""Tests of the ``ftol``, ``gtol`` and ``xtol`` stopping criteria of the native solvers."""

import pytest
import torch

import piazzi
from piazzi._common import function_change_small, gradient_small, relative_step_small

F64 = torch.float64
X0 = torch.tensor([-1.2, 1.0], dtype=F64)


def residuals(x):
    """Rosenbrock plus a pull towards x0 = 3: a non-zero minimum, where a relative ftol can work."""
    return torch.stack([10 * (x[1] - x[0] ** 2), 1 - x[0], 0.3 * (x[0] - 3)])


def rosenbrock_scalar(x):
    return 0.5 * residuals(x).square().sum()


def run(solver, **kwargs):
    """Run Rosenbrock with ``solver``, a name from ``SOLVERS``, and tight default tolerances."""
    kwargs.setdefault("step_tol", 1e-12)
    if solver == "lbfgs":
        return piazzi.minimize(rosenbrock_scalar, X0, options={"max_iter": 500, **kwargs})
    return piazzi.least_squares(residuals, X0, method=solver, max_iter=500, **kwargs)


SOLVERS = ["lm", "gn", "dogleg", "lbfgs"]


@pytest.mark.parametrize("solver", SOLVERS)
def test_tolerances_are_off_by_default(solver):
    base = run(solver)
    off = run(solver, ftol=0.0, gtol=0.0, xtol=0.0)
    assert (base.n_iter, base.message) == (off.n_iter, off.message)
    assert torch.equal(base.x, off.x)


@pytest.mark.parametrize("solver", SOLVERS)
def test_gtol_stops_at_x0_when_the_gradient_is_small_enough(solver):
    res = run(solver, gtol=1e6)  # |g(x0)| for Rosenbrock from (-1.2, 1) is a few hundred
    assert res.converged and res.message == "gradient below gtol"
    assert res.n_iter == 0 and torch.equal(res.x, X0)


@pytest.mark.parametrize("solver", SOLVERS)
def test_gtol_stops_earlier_than_the_default(solver):
    full = run(solver)
    res = run(solver, gtol=1e-2)
    assert res.converged and res.message == "gradient below gtol"
    assert 0 < res.n_iter < full.n_iter
    g = torch.autograd.functional.jacobian(rosenbrock_scalar, res.x)
    assert g.abs().max() <= 1e-2


@pytest.mark.parametrize("solver", SOLVERS)
def test_ftol_stops_earlier_than_the_default(solver):
    full = run(solver)
    res = run(solver, ftol=1e-1)
    assert res.converged and res.message == "function change below ftol"
    assert 0 < res.n_iter < full.n_iter
    assert res.fun >= full.fun


@pytest.mark.parametrize("solver", SOLVERS)
def test_ftol_applies_to_an_accepted_step_only(solver):
    # ftol=2 is met by any accepted step (the change is at most the larger of the two values), so it
    # stops after the first accepted iteration, never at x0.
    res = run(solver, ftol=2.0)
    assert res.converged and res.message == "function change below ftol"
    assert not torch.equal(res.x, X0) and res.fun < rosenbrock_scalar(X0)


@pytest.mark.parametrize("solver", SOLVERS)
def test_xtol_stops_earlier_than_a_tight_step_tol(solver):
    full = run(solver)
    res = run(solver, xtol=1e-2)
    assert res.converged and res.message == "step below step_tol"
    assert res.n_iter < full.n_iter
    if solver != "lbfgs":  # L-BFGS can take short steps along the valley
        assert torch.allclose(res.x, full.x, atol=0.5)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", ["ftol", "gtol", "xtol"])
def test_negative_tolerances_are_rejected(solver, name):
    with pytest.raises(ValueError, match=name):
        run(solver, **{name: -1.0})


def test_float32_ftol():
    t = torch.linspace(0, 4, 40)
    y = 2.5 * torch.exp(-1.3 * t) + 0.05 * torch.sin(7 * t)  # a non-zero residual at the minimum
    res = piazzi.least_squares(lambda th: th[0] * torch.exp(-th[1] * t) - y, torch.tensor([1.0, 0.5]), ftol=1e-3)
    assert res.converged and res.message == "function change below ftol"
    assert res.x.dtype == torch.float32


def test_helpers():
    assert not function_change_small(0.0, 1.0, 1.0)  # off
    assert function_change_small(1e-3, 1.0, 1.0005) and not function_change_small(1e-3, 1.0, 1.1)
    assert function_change_small(1e-3, 0.0, 0.0)  # tiny floor: a zero loss does not divide by zero
    assert not gradient_small(0.0, 0.0)  # off: an exactly zero gradient is handled by the solvers themselves
    assert gradient_small(1e-3, 1e-3) and not gradient_small(1e-3, 2e-3)


def test_relative_step_is_scale_free():
    x, step = torch.tensor([1e6, 2e6], dtype=F64), torch.tensor([1.0, 1.0], dtype=F64)
    assert relative_step_small(1e-5, None, x, step)  # |step| ~ 1.4 against |x| ~ 2.2e6
    assert not relative_step_small(1e-5, None, x / 1e6, step / 1e6 * 1e3)
    assert not relative_step_small(0.0, None, x, step)


def test_relative_step_on_a_manifold_uses_the_entry_scales():
    pose = torch.eye(4, dtype=F64)
    pose[:3, 3] = torch.tensor([100.0, 0.0, 0.0], dtype=F64)
    manifold = piazzi.SE3()
    tiny, big = torch.full((6,), 1e-9, dtype=F64), torch.full((6,), 1e-1, dtype=F64)
    assert relative_step_small(1e-6, manifold, pose, tiny)
    assert not relative_step_small(1e-6, manifold, pose, big)
