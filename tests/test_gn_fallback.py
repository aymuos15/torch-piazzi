"""Gauss-Newton must not report convergence after a steepest-descent fallback step (#78).

When the linear solve is not a descent direction (an indefinite ``H``, a failed or inexact custom solver), Gauss-Newton
falls back to a gradient step. The length of a gradient step is no estimate of the distance to the minimiser, so a
short one is not convergence: it only means that the gradient is small.
"""

import pytest
import torch

import piazzi

F64 = torch.float64
SLOPE = 1e-6  # cost 0.5 * SLOPE^2 * (x - 100)^2: the minimum is at 100 but the gradient is tiny everywhere


def system(x, H=None):
    g = SLOPE**2 * (x - 100.0)
    H = torch.full((1, 1), SLOPE**2, dtype=F64) if H is None else H
    return 0.5 * SLOPE**2 * (x - 100.0) ** 2, g, H


def indefinite(x):
    return system(x, -torch.ones(1, 1, dtype=F64))


def nan_solver(model, damping):
    return torch.full_like(model.g, float("nan"))


X0 = torch.zeros(1, dtype=F64)


@pytest.mark.parametrize("case", ["indefinite H", "failing solver"])
def test_a_short_fallback_step_is_not_convergence(case):
    if case == "indefinite H":
        res = piazzi.gauss_newton(indefinite, X0, method="gn")
    else:
        res = piazzi.gauss_newton(system, X0, method="gn", linear_solver=nan_solver)
    assert not res.converged, (res.x, res.message)  # x is nowhere near the minimum at 100
    assert res.message == "max_iter reached"  # the gradient steps go on, tiny as they are
    assert torch.isfinite(res.x).all() and res.fun <= system(X0)[0]


def test_a_gradient_tolerance_still_ends_a_run_on_fallback_steps_as_converged():
    res = piazzi.gauss_newton(indefinite, X0, method="gn", gtol=1e-3)
    assert res.converged and res.message == "gradient below gtol"


def test_a_zero_gradient_is_still_convergence_whatever_the_curvature():
    res = piazzi.gauss_newton(indefinite, torch.full((1,), 100.0, dtype=F64), method="gn")
    assert res.converged and res.message == "gradient is zero"


def test_a_healthy_gauss_newton_step_still_converges():
    res = piazzi.gauss_newton(system, X0, method="gn", max_step=1e3)
    assert res.converged and res.message == "step below step_tol"
    torch.testing.assert_close(res.x, torch.full((1,), 100.0, dtype=F64), rtol=1e-6, atol=0)


def test_the_noise_floor_exit_is_not_taken_on_a_fallback_step():
    """The line search fails on a gradient step of 3e-5 whose predicted decrease (9e-10) is below the loss's noise.

    "Predicted decrease below rounding noise" says that the minimiser has been reached when the step is a Gauss-Newton
    one; for a gradient step it only says that the gradient is small.
    """

    def noisy(x):
        # the loss rises by 1e-10 at any other point, less than its rounding noise 8 eps * 1e6
        loss = torch.tensor(1e6 + (0.0 if x.abs().item() == 0 else 1e-10), dtype=F64)
        return loss, torch.full_like(x, -3e-5), -torch.ones(1, 1, dtype=F64)

    res = piazzi.gauss_newton(noisy, X0, method="gn")
    assert not res.converged, (res.x, res.message)
    assert res.message == "line search failed"
