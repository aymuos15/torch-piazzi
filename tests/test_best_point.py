"""The result of every solver is the best point it evaluated (#63).

The native solvers accept only steps that do not raise the loss (beyond ``hz_epsilon`` for Hager-Zhang), so
their last iterate is the best; ``torch.optim`` methods are not monotone, and ``minimize`` returns the best
point seen instead. Every objective evaluation is recorded here, trial points included, and compared with the
result, also when the objective is NaN somewhere: a non-finite trial point must be rejected.
"""

import math

import pytest
import torch

import piazzi

C = torch.tensor([0.7, -0.4])
SCALE = torch.tensor([1.0, 3.0])

CASES = ["plain", "nan_region", "nan_ball"]


def make_problem(case, dtype, minimiser):
    """Residuals ``(x - c) * [1, 3] + 0.3 sin(3x)`` and a log of every finite cost evaluated."""
    c, scale = C.to(dtype), SCALE.to(dtype)
    log = []

    def invalid(x):
        if case == "nan_region":
            return bool((x < -0.5).any())
        if case == "nan_ball":
            return bool((x - minimiser).norm() < 0.05)
        return False

    def residual(x):
        r = (x - c) * scale + 0.3 * torch.sin(3 * x)
        if invalid(x):
            return r * math.nan  # keeps the graph, so that autograd gives a NaN gradient
        log.append(0.5 * (r.detach() ** 2).sum().item())
        return r

    def cost(x):
        return 0.5 * (residual(x) ** 2).sum()

    return residual, cost, log


SOLVERS = {
    "lbfgs_armijo": ("cost", lambda f, x0, **kw: piazzi.lbfgs(f, x0, lr=3.0, **kw)),
    "lbfgs_strong_wolfe": ("cost", lambda f, x0, **kw: piazzi.lbfgs(f, x0, lr=3.0, line_search="strong_wolfe", **kw)),
    "lbfgs_hager_zhang": ("cost", lambda f, x0, **kw: piazzi.lbfgs(f, x0, lr=3.0, line_search="hager_zhang", **kw)),
    "lm": ("residual", lambda f, x0, **kw: piazzi.least_squares(f, x0, method="lm", **kw)),
    "gn": ("residual", lambda f, x0, **kw: piazzi.least_squares(f, x0, method="gn", **kw)),
    "dogleg": ("residual", lambda f, x0, **kw: piazzi.least_squares(f, x0, method="dogleg", **kw)),
    "trf": ("residual", lambda f, x0, **kw: piazzi.least_squares(f, x0, method="trf", **kw)),
}


@pytest.fixture(scope="module")
def minimiser():
    """The minimiser of the unconstrained problem, in float64, found without any invalid region."""
    _, cost, _ = make_problem("plain", torch.float64, C)
    return piazzi.lbfgs(cost, torch.tensor([0.0, 0.0], dtype=torch.float64), max_iter=200).x


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=["f64", "f32"])
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("solver", SOLVERS)
def test_native_solvers_return_the_best_finite_point(solver, case, dtype, minimiser):
    kind, run = SOLVERS[solver]
    residual, cost, log = make_problem(case, dtype, minimiser.to(dtype))
    x0 = torch.tensor([1.5, 1.0], dtype=dtype)
    res = run(cost if kind == "cost" else residual, x0, max_iter=50)
    assert torch.isfinite(res.x).all() and torch.isfinite(res.fun)
    assert log, "the objective was never evaluated at a finite point"
    best = min(log)
    # fun is the cost at result.x, and no finite value evaluated on the way was lower (up to rounding; the
    # Hager-Zhang line search may accept a rise of hz_epsilon * |loss|, whose default is 1e-6).
    assert res.fun.item() <= best * (1 + 1e-6) + (1e-6 if dtype == torch.float32 else 1e-12)
    assert res.fun.item() == pytest.approx(cost(res.x).item(), rel=1e-4, abs=1e-6)


@pytest.mark.parametrize("solver", SOLVERS)
def test_nan_at_x0_is_reported(solver):
    kind, run = SOLVERS[solver]

    def residual(x):
        return torch.full_like(x, math.nan)

    def cost(x):
        return (x * math.nan).sum()

    res = run(cost if kind == "cost" else residual, torch.tensor([1.0, 2.0], dtype=torch.float64), max_iter=10)
    assert not res.converged and res.n_iter == 0
    assert res.message == "objective is not finite at x0"
    assert torch.equal(res.x, torch.tensor([1.0, 2.0], dtype=torch.float64))


@pytest.mark.parametrize("optimizer", [torch.optim.Adam, torch.optim.SGD, torch.optim.Rprop, torch.optim.LBFGS])
@pytest.mark.parametrize("case", CASES)
def test_torch_optim_methods_return_the_best_finite_point(optimizer, case, minimiser):
    _, cost, log = make_problem(case, torch.float64, minimiser)
    options = {"lr": 0.5} if optimizer is not torch.optim.LBFGS else {"lr": 3.0}
    res = piazzi.minimize(cost, torch.tensor([1.5, 1.0], dtype=torch.float64), optimizer, options=options)
    assert torch.isfinite(res.x).all() and torch.isfinite(res.fun)
    assert res.fun.item() == min(log)


@pytest.mark.parametrize("solver", SOLVERS)
def test_native_solvers_never_accept_a_step_uphill(solver, minimiser):
    """Per iteration: a step raises the loss by at most hz_epsilon * abs(loss), the Hager-Zhang tolerance."""
    kind, run = SOLVERS[solver]
    residual, cost, _ = make_problem("plain", torch.float64, minimiser)
    infos = []
    run(
        cost if kind == "cost" else residual,
        torch.tensor([1.5, 1.0], dtype=torch.float64),
        max_iter=50,
        callback=infos.append,
    )
    assert infos
    for i in infos:
        assert i.fun.item() <= i.fun_start.item() * (1 + 1e-6) + 1e-14
        assert i.accepted or i.fun.item() == i.fun_start.item()
