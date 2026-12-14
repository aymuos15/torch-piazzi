"""The vectorised phases of batched L-BFGS and BFGS, against the problems' generators.

With ``vectorised=True`` the problems advance together in tensor operations (``piazzi._lbfgs.QuasiNewtonPhases``, run by
``piazzi._batch_driver``). Their dot products are sums over the rows of a batch, which can round differently from the
``torch.dot`` of single runs, so a problem's path may differ from its generator's in the last bits
(:func:`test_phases_against_single_runs_to_a_tolerance`). With the generators' dot products replaced by the phases'
(the ``row_sums`` fixture, on for every other test), each problem must take its generator's path in a batched run
without the phases (``vectorised=False``) bit for bit, with the same evaluations and the same message: on the small
problems here, a sum over a row rounds the same for one vector as in a batch.
"""

import math

import pytest
import torch
from test_batched_minimize import rosenbrock

import piazzi
import piazzi._lbfgs as qn

D = torch.float64
SINGLE_RUN = {"dot": qn.dot, "matvec": qn.matvec}


@pytest.fixture(autouse=True)
def row_sums(monkeypatch):
    """The generators' dot products as the phases' (single runs with them follow the phases bit for bit)."""
    monkeypatch.setattr(qn, "dot", qn.rows_dot)
    monkeypatch.setattr(qn, "matvec", qn.rows_matvec)


# The settings each comparison runs: the defaults, a short history, xtol in place of step_tol, ftol, gtol, small steps
# (many iterations), no backtracking (failed searches and steepest-descent tries), and a long first step.
OPTIONS = [
    {},
    {"history_size": 3},
    {"xtol": 1e-6, "step_tol": 0.0},
    {"ftol": 1e-10},
    {"gtol": 1e-6},
    {"max_step": 0.05},
    {"max_backtracks": 0},
    {"lr": 4.0, "max_step": math.inf},
]


def batch(B=64, n=4, dtype=D, seed=0):
    gen = torch.Generator().manual_seed(seed)
    x0 = (2 * torch.randn(B, n, generator=gen, dtype=D)).to(dtype)
    return x0, (torch.linspace(5.0, 30.0, B, dtype=D).to(dtype),)


def same_runs(a, b):
    """Each problem ends at the same point, loss, counts and message, bit for bit."""
    assert a.message == b.message
    torch.testing.assert_close(a.x, b.x, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(a.fun, b.fun, rtol=0, atol=0, equal_nan=True)
    for name in ("n_iter", "n_fun_grad", "n_fun", "n_system", "converged"):
        assert torch.equal(getattr(a, name), getattr(b, name)), name
    torch.testing.assert_close(a.recorded_best_fun, b.recorded_best_fun, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(a.recorded_best_x, b.recorded_best_x, rtol=0, atol=0, equal_nan=True)


def both(fun, x0, method="lbfgs", **kwargs):
    a = piazzi.minimize_batched(fun, x0, method, vectorised=False, **kwargs)
    b = piazzi.minimize_batched(fun, x0, method, vectorised=True, **kwargs)
    same_runs(a, b)
    return b


@pytest.mark.parametrize("options", OPTIONS, ids=str)
@pytest.mark.parametrize("dtype", [D, torch.float32])
@pytest.mark.parametrize("method", ["lbfgs", "bfgs"])
def test_each_problem_takes_its_generators_path(method, dtype, options):
    if method == "bfgs" and "history_size" in options:
        pytest.skip("bfgs keeps the dense inverse Hessian")
    x0, args = batch(dtype=dtype)
    res = both(rosenbrock, x0, method, args=args, options={"max_iter": 300, **options})
    if not options.get("max_backtracks", 1):
        assert any(m.startswith("line search failed") for m in res.message) or (res.n_fun == 0).all()


def test_float32_noise_floor_verdicts():
    """Near a zero residual in float32, runs end on the evidence of a failed search ("step below the resolution of x",
    "step below step_tol" from a near full step): the phases weigh it as the generators do."""
    x0, args = batch(256, dtype=torch.float32, seed=1)
    res = both(rosenbrock, x0, args=args, options={"max_iter": 500, "step_tol": 1e-6})
    assert "step below the resolution of x" in res.message
    assert res.converged.all(), set(res.message)


class _NanGradient(torch.autograd.Function):
    """The identity on the losses, whose gradient is NaN for the rows of ``broken``."""

    @staticmethod
    def forward(ctx, loss, broken):
        ctx.save_for_backward(broken)
        return loss.clone()

    @staticmethod
    def backward(ctx, grad):
        (broken,) = ctx.saved_tensors
        return torch.where(broken, math.nan, grad), None


def test_non_finite_starts_trials_and_gradients():
    """A start with a non-finite loss stops at once, a trial with an infinite loss is rejected, and an accepted trial
    whose gradient is not finite stops the run: each problem as its generator."""

    def fun(x, a, wall, fragile):
        loss = rosenbrock(x, a)
        loss = torch.where(x[:, 0] > wall, torch.full_like(loss, math.inf), loss)  # beyond the wall: infinite trials
        return _NanGradient.apply(loss, fragile & (x[:, 0] > 0.5).detach())

    x0, (a,) = batch(32)
    x0[:, 0] = -x0[:, 0].abs()  # every start left of the wall and of x[0] = 0.5
    wall = torch.full((32,), 1.2, dtype=D)
    fragile = torch.zeros(32, dtype=torch.bool)
    fragile[::4] = True  # a NaN gradient once x[0] > 0.5
    x0[1, 0] = math.nan
    res = both(fun, x0, args=(a, wall, fragile), options={"max_iter": 300})
    assert res.message[1] == "objective is not finite at x0" and res.n_iter[1] == 0
    assert "gradient is not finite" in res.message
    assert (res.n_fun > 0).any()


def test_a_step_that_does_not_move_x():
    """One ulp from a minimiser, a gradient of rounding size gives a step that leaves x unchanged, and the Armijo test
    accepts it when its bound rounds to the loss. That ends the run: as converged when the decrease predicted (about
    4e-33) is below the rounding noise of the loss (an offset of 1), else not (an offset of 2e-19, whose rounding
    noise is ten times smaller than the decrease predicted, and whose ulp hides the Armijo bound)."""
    c = torch.linspace(1.0, 1.9, 16, dtype=D)[:, None].repeat(1, 2)
    x0 = torch.nextafter(c, torch.full_like(c, 3.0))
    offset = torch.where(torch.arange(16) % 2 == 0, 1.0, 2e-19).to(D)

    def fun(x, c, offset):
        return offset + 0.1 * ((x - c) ** 2).sum(-1)

    res = both(fun, x0, args=(c, offset), options={"max_iter": 50})
    assert set(res.message[::2]) == {"predicted decrease below rounding noise"} and res.converged[::2].all()
    assert set(res.message[1::2]) == {"step does not change x"} and not res.converged[1::2].any()


def test_no_free_parameters():
    def fun(x, a):
        return a + x.sum(-1)

    res = both(fun, torch.zeros(16, 0, dtype=D), args=(torch.ones(16, dtype=D),))
    assert set(res.message) == {"no free parameters"} and res.converged.all()


@pytest.mark.parametrize("method", ["lbfgs", "bfgs"])
def test_registration_on_se3_with_a_shared_scale(method):
    """Rigid registrations on SE(3), with and without a shared x_scale: the phases retract through one batched plus.

    To a tolerance, not bit for bit: the batched exponential of SE(3) rounds differently from one point at a time.
    """
    gen = torch.Generator().manual_seed(0)
    B = 24
    P = 5 * torch.randn(B, 20, 3, generator=gen, dtype=D) + torch.tensor([10.0, 8.0, -6.0], dtype=D)
    T = piazzi.se3_exp(0.5 * torch.randn(B, 6, generator=gen, dtype=D))
    Q = P @ T[:, :3, :3].mT + T[:, None, :3, 3]

    def fun(X, P, Q):
        r = P @ X[:, :3, :3].mT + X[:, None, :3, 3] - Q
        return 0.5 * r.reshape(len(X), -1).square().sum(-1)

    x0 = torch.eye(4, dtype=D).expand(B, 4, 4).clone()
    scale = torch.tensor([0.1, 0.1, 0.1, 1.0, 1.0, 1.0], dtype=D)
    for x_scale in (None, scale):
        options = {"max_iter": 2000, "step_tol": 1e-10}
        kwargs = {"args": (P, Q), "manifold": piazzi.SE3(), "x_scale": x_scale, "options": options}
        a = piazzi.minimize_batched(fun, x0, method, vectorised=False, **kwargs)
        b = piazzi.minimize_batched(fun, x0, method, vectorised=True, **kwargs)
        assert b.converged.all(), set(b.message)
        torch.testing.assert_close(b.x, T, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(b.x, a.x, atol=1e-10, rtol=0)


def test_chunked_calls_and_finished_problems():
    """Calls split by max_batch give the same runs, and a problem is evaluated exactly as often as it counts."""
    x0, (a,) = batch(40)
    x0[0] = 1.0  # the minimiser: a zero gradient at x0
    rows = torch.zeros(40, dtype=torch.long)

    def fun(x, a, ids):
        rows.index_add_(0, ids, torch.ones_like(ids))
        return rosenbrock(x, a)

    args = (a, torch.arange(40))
    whole = piazzi.minimize_batched(fun, x0, args=args, vectorised=True, options={"max_iter": 300})
    assert torch.equal(rows, whole.n_fun_grad + whole.n_fun)
    assert whole.message[0] == "gradient is zero" and whole.n_iter[0] == 0
    chunked = piazzi.minimize_batched(fun, x0, args=args, vectorised=True, max_batch=7, options={"max_iter": 300})
    same_runs(whole, chunked)


def test_deferred_gradients_take_one_backward_per_call():
    """The accepted trials of a call get their gradients from one backward through its graph."""
    calls, backwards = [], []

    class Counted(torch.autograd.Function):
        @staticmethod
        def forward(ctx, loss):
            return loss.clone()

        @staticmethod
        def backward(ctx, grad):
            backwards.append(grad.shape[0])
            return grad

    def fun(x, a):
        calls.append(x.shape[0])
        return Counted.apply(rosenbrock(x, a))

    x0, args = batch(32)
    res = piazzi.minimize_batched(fun, x0, args=args, vectorised=True, options={"max_iter": 300})
    assert res.converged.all()
    assert len(backwards) <= len(calls)
    assert int(res.n_fun_grad.sum() + res.n_fun.sum()) == sum(calls)


def test_auto_uses_the_phases_from_16_problems(monkeypatch):
    created = []
    original = qn.QuasiNewtonPhases.__init__

    def counted(self, *args, **kwargs):
        created.append(True)
        original(self, *args, **kwargs)

    monkeypatch.setattr(qn.QuasiNewtonPhases, "__init__", counted)
    for B, expected in ((15, 0), (16, 1)):
        created.clear()
        x0, args = batch(B)
        piazzi.minimize_batched(rosenbrock, x0, args=args, options={"max_iter": 5})
        assert len(created) == expected, B


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"method": "hzcg"}, "method='hzcg'"),
        ({"options": {"line_search": "strong_wolfe"}}, "line_search='strong_wolfe'"),
        ({"bounds": (-1.0, 1.0)}, "bounds"),
        ({"callback": lambda info: False}, "a callback"),
        ({"verbose": True}, "a callback or verbose"),
        ({"options": {"value_fun": rosenbrock}}, "a value_fun"),
        ({"x_scale": torch.ones(16, 4, dtype=D)}, "an x_scale per problem"),
    ],
)
def test_runs_the_phases_do_not_cover_are_refused(kwargs, reason):
    x0, args = batch(16)
    with pytest.raises(ValueError, match="vectorised phases do not cover this run") as err:
        piazzi.minimize_batched(rosenbrock, x0, args=args, vectorised=True, **kwargs)
    assert reason in str(err.value)
    with pytest.raises(ValueError, match="vectorised must be"):
        piazzi.minimize_batched(rosenbrock, x0, args=args, vectorised="yes")


def test_a_single_runs_checks_come_first():
    x0, args = batch(16)
    with pytest.raises(ValueError, match="history_size must be at least 1"):
        piazzi.minimize_batched(rosenbrock, x0, args=args, vectorised=True, options={"history_size": 0})


@pytest.mark.parametrize("dtype", [D, torch.float32])
@pytest.mark.parametrize("method", ["lbfgs", "bfgs"])
def test_phases_against_single_runs_to_a_tolerance(method, dtype, monkeypatch):
    """With the dot products of single runs (``torch.dot``), the paths may differ in the last bits and then diverge
    near a tolerance; each problem still ends converged at the same minimiser, to a tolerance."""
    for name, function in SINGLE_RUN.items():
        monkeypatch.setattr(qn, name, function)
    x0, args = batch(dtype=dtype)
    options = {"max_iter": 300}
    a = piazzi.minimize_batched(rosenbrock, x0, method, args=args, vectorised=False, options=options)
    b = piazzi.minimize_batched(rosenbrock, x0, method, args=args, vectorised=True, options=options)
    assert a.converged.all() and b.converged.all()
    tolerance = 1e-5 if dtype == D else 2e-2
    torch.testing.assert_close(b.x, a.x, atol=tolerance, rtol=0)
