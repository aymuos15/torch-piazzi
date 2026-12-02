"""Gauss-Newton must not report convergence after a steepest-descent fallback step (#78).

When the linear solve is not a descent direction (an indefinite ``H``, a failed or inexact custom solver), Gauss-Newton
falls back to a gradient step. The length of a gradient step is no estimate of the distance to the minimiser, so a
short one is not convergence: it only means that the gradient is small.
"""

import pytest
import torch

import piazzi

SLOPE = 1e-6  # cost 0.5 * SLOPE^2 * (x - 100)^2: the minimum is at 100 but the gradient is tiny everywhere
NO_DESCENT = "no descent direction from the curvature model"


def system(x, H=None):
    g = SLOPE**2 * (x - 100.0)
    H = torch.full((1, 1), SLOPE**2, dtype=torch.float64) if H is None else H
    return (0.5 * SLOPE**2 * (x - 100.0) ** 2).sum(), g, H


def indefinite(x):
    return system(x, -torch.ones(1, 1, dtype=torch.float64))


def nan_solver(model, damping):
    return torch.full_like(model.g, float("nan"))


X0 = torch.zeros(1, dtype=torch.float64)


def run(case, **kwargs):
    if case == "indefinite H":
        return piazzi.gauss_newton(indefinite, X0, method="gn", **kwargs)
    return piazzi.gauss_newton(system, X0, method="gn", linear_solver=nan_solver, **kwargs)


@pytest.mark.parametrize("case", ["indefinite H", "failing solver"])
def test_a_short_fallback_step_is_not_convergence(case):
    res = run(case)
    assert not res.converged, (res.x, res.message)  # x is nowhere near the minimum at 100
    assert torch.isfinite(res.x).all() and res.fun <= system(X0)[0]


@pytest.mark.parametrize("case", ["indefinite H", "failing solver"])
def test_a_solver_that_keeps_failing_ends_the_run_early_with_a_message(case):
    """Gradient steps of 1e-10 are not worth a full evaluation of the system each until max_iter."""
    res = run(case, max_rejections=7)
    assert not res.converged and res.message == NO_DESCENT
    assert res.n_system == 8  # the start and seven short fallback steps
    # The tolerance is the one of the rejected steps of Levenberg-Marquardt: by default 20, not max_iter = 100.
    assert run(case).n_system == 21


@pytest.mark.parametrize("ftol", [1e-6, 1e-10])
@pytest.mark.parametrize("case", ["indefinite H", "failing solver"])
def test_a_function_tolerance_does_not_end_a_run_on_a_fallback_step(case, ftol):
    """The loss change of a gradient step only reflects the size of the gradient, like its length."""
    res = run(case, ftol=ftol)
    assert not res.converged and res.message == NO_DESCENT, (res.x, res.message)


def test_a_gradient_tolerance_ends_a_run_on_fallback_steps_as_converged():
    """The gradient of 0.25 * (x - 1)^2 halves along its own steps: the 19 iterations before gtol are fallback steps."""

    def halving(x):
        return (0.25 * (x - 1.0) ** 2).sum(), 0.5 * (x - 1.0), -torch.ones(1, 1, dtype=torch.float64)

    res = piazzi.gauss_newton(halving, X0, method="gn", gtol=1e-6)
    assert res.converged and res.message == "gradient below gtol"
    assert res.n_iter > 10  # steps were taken: the test is not satisfied by the start


def test_a_zero_gradient_is_still_convergence_whatever_the_curvature():
    res = piazzi.gauss_newton(indefinite, torch.full((1,), 100.0, dtype=torch.float64), method="gn")
    assert res.converged and res.message == "gradient is zero"


def test_a_healthy_gauss_newton_step_still_converges():
    res = piazzi.gauss_newton(system, X0, method="gn", max_step=1e3)
    assert res.converged and res.message == "step below step_tol"
    torch.testing.assert_close(res.x, torch.full((1,), 100.0, dtype=torch.float64), rtol=1e-6, atol=0)


def test_the_noise_floor_exit_is_not_taken_on_a_fallback_step():
    """The line search fails on a gradient step of 3e-5 whose predicted decrease (9e-10) is below the loss's noise.

    "Predicted decrease below rounding noise" says that the minimiser has been reached when the step is a Gauss-Newton
    one; for a gradient step it only says that the gradient is small.
    """

    def noisy(x):
        # the loss rises by 1e-10 at any other point, less than its rounding noise 8 eps * 1e6
        loss = torch.tensor(1e6 + (0.0 if x.abs().item() == 0 else 1e-10), dtype=torch.float64)
        return loss, torch.full_like(x, -3e-5), -torch.ones(1, 1, dtype=torch.float64)

    res = piazzi.gauss_newton(noisy, X0, method="gn")
    assert not res.converged, (res.x, res.message)
    assert res.message == "line search failed"


@pytest.mark.parametrize("damping", ["identity", "marquardt"])
def test_lm_float32_solve_many_rejections_does_not_overflow(damping):
    """Regression (#74): lam grew by 2^210 over max_rejections rejections and overflowed float32."""
    # A consistently uphill custom step forces damping to grow, independently of roundoff
    # in a particular ill-conditioned solve or the size of an accepted step.
    dampings = []

    def uphill(model, ridge):
        dampings.append(ridge.item())
        return model.g / (model.diag() + ridge)

    res = piazzi.least_squares(
        lambda x: x,
        torch.ones(1, dtype=torch.float32),
        method="lm",
        damping=damping,
        solve_dtype=torch.float32,
        linear_solver=uphill,
    )
    assert res.x.item() == 1 and not res.converged
    assert res.message == "too many rejected steps in a row"
    assert res.n_iter == 20
    assert max(dampings) == pytest.approx(torch.finfo(torch.float32).max / 8)


@pytest.mark.parametrize("damping", ["identity", "marquardt"])
@pytest.mark.parametrize("scale", [1e-9, 1e12])
def test_lm_float32_solve_damping_cap_is_scale_invariant(damping, scale):
    """The damping cap is relative to H, so an objective multiplied by a constant ends alike."""
    t = torch.linspace(0, 1, 40, dtype=torch.float64)
    V = torch.stack([t**k for k in range(10)], dim=1).float()
    y = V @ torch.ones(10)
    res = piazzi.least_squares(
        lambda c: scale * (V @ c - y),
        torch.zeros(10),
        method="lm",
        damping=damping,
        solve_dtype=torch.float32,
        max_iter=200,
        step_tol=1e-9,
    )
    assert torch.isfinite(res.x).all()
    assert res.message == "too many rejected steps in a row"
