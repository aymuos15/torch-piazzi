"""Stopping rules of lbfgs and bfgs without units: no default step_tol (#130), a stall needs a gradient (#151)."""

from __future__ import annotations

import math

import pytest
import torch

import piazzi
from piazzi.benchmark import get_problem

D = torch.float64
METHODS = [piazzi.lbfgs, piazzi.bfgs]


def linear_fit(scale: float):
    """The same 30 x 9 least-squares problem with ``x`` in other units: the loss is rescaled so that every step is the
    same, apart from the units of ``x``. Returns the loss, the start and the minimiser."""
    B = torch.randn(30, 9, dtype=D, generator=torch.Generator().manual_seed(7))
    y = torch.randn(30, dtype=D, generator=torch.Generator().manual_seed(8))
    x_opt = torch.linalg.lstsq(B, (y * scale)[:, None]).solution[:, 0]

    def loss(x):
        return 0.5 * (B @ x - y * scale).square().sum() / scale**2

    return loss, torch.zeros(9, dtype=D), x_opt


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("scale", [1.0, 1e-4, 1e-6])
def test_converged_means_a_minimiser_whatever_the_units_of_x(method, scale):
    # #130: step_tol=1e-5 was an absolute length, so with the solution at 4e-7 a step of 1e-5 ended the run at a
    # relative error of 0.43 (0.097 at 4e-5), with converged=True.
    loss, x0, x_opt = linear_fit(scale)
    res = method(loss, x0)
    assert res.converged, res.message
    assert ((res.x - x_opt).abs().max() / x_opt.abs().max()).item() < 1e-6, res.message


@pytest.mark.parametrize("method", METHODS)
def test_a_short_step_along_a_curved_valley_is_not_convergence(method):
    # #151: from (-120, 100) BFGS took steps below 1e-5 (relative 1e-8) at a loss of 64, with a gradient of 0.55.
    p = get_problem("scipy.rosen", n=2)
    res = method(lambda x: 0.5 * p.fun(x).square().sum(), p.starts[2].clone(), max_iter=5000)
    assert res.fun.item() < 1e-12, (res.message, res.fun.item())
    assert res.converged, res.message


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("c", [1e-9, 1e9])
def test_the_stall_rule_does_not_depend_on_the_units_of_the_loss(method, c):
    # The relative gradient divides by the loss: multiplying the loss by a constant leaves the verdict unchanged.
    p = get_problem("scipy.rosen", n=2)
    res = method(lambda x: c * 0.5 * p.fun(x).square().sum(), p.starts[2].clone(), max_iter=5000)
    assert res.converged and res.fun.item() / c < 1e-12, (res.message, res.fun.item() / c)


def test_step_tol_and_xtol_are_off_by_default_and_stay_unconditional():
    # Your own criteria are enough: they end the run at a point with a large gradient, as they say.
    p = get_problem("scipy.rosen", n=2)

    def loss(x):
        return 0.5 * p.fun(x).square().sum()

    res = piazzi.lbfgs(loss, p.starts[1].clone(), step_tol=1.0)
    assert res.converged and res.message == "step below step_tol" and res.fun.item() > 1.0
    assert piazzi.lbfgs(loss, p.starts[1].clone(), max_iter=5000).fun.item() < 1e-12


def test_a_batch_takes_the_same_rule():
    # The vectorised phases apply the same stall rule as a single run: every start of Rosenbrock reaches the minimiser.
    p = get_problem("scipy.rosen", n=2)
    x0 = torch.stack([s.clone() for s in p.starts])
    res = piazzi.minimize_batched(
        torch.vmap(lambda x: 0.5 * p.fun(x).square().sum()), x0, method="bfgs", options={"max_iter": 5000}
    )
    assert res.converged.all(), res.message
    assert (res.fun < 1e-12).all(), res.fun


def test_far_starts_in_float32_reach_the_minimiser():
    # In float32 the built-in step rule is 16 ulps of x, and from a far start a gradient check with the floor
    # r * abs(f0) alone let almost any gradient pass: lbfgs from (-120, 100) claimed convergence at a loss of 68, bfgs
    # from (-12, 10) at 9.2 (#151 in float32). The unit-floor check of Dennis and Schnabel must pass as well.
    p = get_problem("scipy.rosen", n=2, dtype=torch.float32)
    for method in METHODS:
        for x0 in ([-12.0, 10.0], [-120.0, 100.0]):
            res = method(lambda x: 0.5 * p.fun(x).square().sum(), torch.tensor(x0), max_iter=5000)
            assert res.converged and res.fun.item() < 1e-6, (method.__name__, x0, res.message, res.fun.item())


def test_a_small_loss_does_not_loosen_the_gradient_check():
    # MGH17's optimal cost is 2.7e-5: with unit floors alone (max(abs(f), 1)) the gradient check passes far from the
    # minimiser, and lbfgs from the first start claimed convergence on the stall rule at a plateau of cost 0.012 (0.7
    # relative error). The stall rule must not claim it. (On Linux x86-64 the run reaches the same plateau and ends on
    # "predicted decrease below rounding noise", the plateau of #202, #210, which this test does not cover.)
    p = get_problem("nist.strd.MGH17")
    res = piazzi.lbfgs(p.objective, p.starts[0].clone(), max_iter=3000)
    stalled = res.converged and res.message == "step and gradient below tolerance"
    assert not stalled or p.log_relative_error(res.fun.item()) > 4, (res.message, res.fun.item())


@pytest.mark.parametrize("method", METHODS)
def test_a_minimiser_at_zero_with_a_zero_loss_ends_the_run(method):
    # Converging to x = 0 with f = 0, every step is a fixed fraction of x and makes measurable progress: the stall
    # rule needs the full step to be short too, by the built-in relative step (whose absolute floor is 1e-24).
    w = torch.tensor([1.0, 10.0, 100.0, 1e3, 1e4], dtype=D)
    res = method(lambda x: 0.5 * (w * x * x).sum() + 0.25 * x.sum() ** 4, torch.ones(5, dtype=D), max_iter=3000)
    assert res.converged and res.fun.item() < 1e-40, (res.message, res.fun.item(), res.n_iter)


def test_a_zero_step_is_below_your_step_tol_when_the_full_step_is_too():
    # NIST's settings (step_tol=1e-8). A step that leaves x unchanged counts as below step_tol, as a backtracked step
    # does, only if the full step was below it too: from Lanczos3's second start it was (4e-12), and the run is solved;
    # from Bennett5's first start it was not (1.7e-8, with a model that predicts a decrease above the rounding noise),
    # and counting the zero step ended the run at 0.6 digits as converged, on a plateau.
    options = {"max_iter": 500, "max_step": math.inf, "step_tol": 1e-8, "ftol": 1e-14}
    p = get_problem("nist.strd.Lanczos3")
    res = piazzi.lbfgs(p.objective, p.starts[1].clone(), **options)
    assert res.converged and res.message == "step below step_tol", res.message
    assert p.log_relative_error(res.fun.item()) > 4
    p = get_problem("nist.strd.Bennett5")
    res = piazzi.lbfgs(p.objective, p.starts[0].clone(), **options)
    assert not res.converged and res.message == "step does not change x", res.message


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_x_scale_does_not_change_when_a_run_is_done(method, dtype):
    # The relative gradient pairs the gradient with x in its own units: with x_scale the solver's gradient is x_scale
    # times larger, and x_scale=1e-4 let the stall rule end float32 runs from (-120, 100) at a loss of 2e10.
    p = get_problem("scipy.rosen", n=2, dtype=dtype)
    res = method(lambda x: 0.5 * p.fun(x).square().sum(), torch.tensor([-120.0, 100.0], dtype=dtype), x_scale=1e-4)
    assert not res.converged or (res.x - 1).abs().max().item() < 1e-2, (res.message, res.fun.item())


def test_the_failed_search_rules_take_the_built_in_step_by_default():
    # With step_tol off, the rules of #131 and #198 (a failed search from the memory with a short last trial at a
    # flat loss is a minimiser) never fired: these float32 registrations near a zero residual, run as one batch with the
    # default options, ended "line search failed twice in a row" at the minimiser. They take the built-in step now.
    from test_solvers import BATCHED_TRANSFORMS

    seeds = {"matmul": [115, 225, 557, 636, 815], "elementwise": [198, 795]}
    g = torch.Generator().manual_seed(0)
    P0 = 5 * torch.randn(30, 3, generator=g, dtype=D) + torch.tensor([100.0, 80.0, -60.0], dtype=D)
    T_true = piazzi.se3_exp(torch.tensor([3.0, -2.0, 5.0, 0.9, -1.2, 0.6], dtype=D))
    for transform, chosen in seeds.items():
        P = torch.stack(
            [
                P0.float() + 1e-5 * torch.randint(-1, 2, P0.shape, generator=torch.Generator().manual_seed(s))
                for s in chosen
            ]
        )
        Q = (P.double() @ T_true[:3, :3].T + T_true[:3, 3]).float()
        apply = BATCHED_TRANSFORMS[transform]

        def loss(T, P, Q, apply=apply):
            return 0.5 * (apply(P, T[:, :3, :3], T[:, :3, 3]) - Q).reshape(len(T), -1).square().sum(-1)

        x0 = torch.eye(4).expand(len(P), 4, 4).clone()
        manifold = piazzi.SE3(pivot=P0.float().mean(0))
        res = piazzi.minimize_batched(
            loss, x0, args=(P, Q), manifold=manifold, vectorised=True, options={"max_iter": 2000}
        )
        error = (res.x.double() - T_true).abs().amax((-2, -1))
        assert (res.converged & (error <= 1e-3)).all(), (transform, res.message)
