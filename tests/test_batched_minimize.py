"""Batched minimisation: each problem runs its own lbfgs, bfgs or hzcg, evaluated with the others in batched calls.

The problems of a batch are checked against their single runs: through ``piazzi.minimize`` on the same batched function
called on one row, which gives the same reductions, and so the same path bit for bit (the gradient of a call comes from
one backward on the sum of its losses, which for one row is that row's own backward).
"""

from __future__ import annotations

import io
import math
import random
from contextlib import redirect_stdout

import pytest
import torch

import piazzi

D = torch.float64
SEARCHES = {
    "lbfgs": ("armijo", "gll", "zh_average", "strong_wolfe", "hager_zhang"),
    "bfgs": ("armijo", "strong_wolfe", "hager_zhang"),
    "hzcg": ("hager_zhang", "strong_wolfe"),
}
CASES = [(method, search) for method, searches in SEARCHES.items() for search in searches]


def rosenbrock(x, a):
    """A Rosenbrock function per row, of weight ``a``: rows independent."""
    return (a[:, None] * (x[:, 1:] - x[:, :-1] ** 2) ** 2).sum(-1) + ((1 - x[:, :-1]) ** 2).sum(-1)


def rosenbrock_batch(B=6, n=4, seed=0):
    gen = torch.Generator().manual_seed(seed)
    x0 = 2 * torch.randn(B, n, generator=gen, dtype=D)
    a = torch.linspace(5.0, 30.0, B, dtype=D)
    return x0, (a,)


def alone(fun, x0, args, method="lbfgs", **kwargs):
    """Each problem solved by itself with piazzi.minimize, on the same batched function (one row)."""
    out = []
    options = dict(kwargs.pop("options", {}))
    value_fun = options.pop("value_fun", None)
    for i in range(len(x0)):
        rows = tuple(a[i : i + 1] for a in args)
        opts = dict(options)
        if value_fun is not None:
            opts["value_fun"] = lambda x, rows=rows: value_fun(x[None], *rows)[0]
        per = {k: (v[i] if isinstance(v, torch.Tensor) and v.dim() == x0.dim() else v) for k, v in kwargs.items()}
        if "bounds" in kwargs and kwargs["bounds"] is not None:
            lb, ub = kwargs["bounds"]
            per["bounds"] = tuple(b[i] if isinstance(b, torch.Tensor) and b.dim() == x0.dim() else b for b in (lb, ub))
        if isinstance(kwargs.get("x_scale"), torch.Tensor) and kwargs["x_scale"].dim() == 2:
            per["x_scale"] = kwargs["x_scale"][i]
        out.append(
            piazzi.minimize(lambda x, rows=rows: _first(fun(x[None], *rows)), x0[i], method, options=opts, **per)
        )
    return out


def _first(out):
    """The first row of a batched output: its loss, or its loss and aux."""
    if isinstance(out, tuple):
        loss, aux = out
        return loss[0], {k: v[0] for k, v in aux.items()}
    return out[0]


def assert_same(res, singles):
    """Each row of a batched result is its single run's result, bit for bit."""
    for i, single in enumerate(singles):
        row = res.row(i)
        torch.testing.assert_close(row.x, single.x, rtol=0, atol=0, equal_nan=True)
        torch.testing.assert_close(row.fun, single.fun, rtol=0, atol=0, equal_nan=True)
        assert (row.n_iter, row.n_fun_grad, row.n_fun, row.n_system) == (
            single.n_iter,
            single.n_fun_grad,
            single.n_fun,
            single.n_system,
        ), i
        assert (row.converged, row.message) == (single.converged, single.message), i


@pytest.mark.parametrize(("method", "search"), CASES)
def test_each_row_takes_its_single_path(method, search):
    """Every method and line search, Armijo's deferred gradients included: rows with rejected trials next to rows
    that accept their first trial, and every row ends where it does alone, with the same counts."""
    x0, args = rosenbrock_batch()
    options = {"line_search": search, "max_iter": 300}
    res = piazzi.minimize_batched(rosenbrock, x0, method, args=args, options=options)
    singles = alone(rosenbrock, x0, args, method, options=options)
    assert_same(res, singles)
    assert res.converged.all(), res.message
    if search in ("armijo", "gll", "zh_average"):
        assert (res.n_fun > 0).any()  # rejected trials, answered by value alone in the same calls as accepted ones


def test_hager_zhang_rows_out_of_step():
    """Hager-Zhang CG, a search that pauses: in the same batch, one row accepts its first trial (a quadratic whose
    step is exact) while another refines its interval with several trials, and each takes its single path."""
    target = torch.tensor([[1.0, -2.0, 0.5], [0.3, 0.2, -0.1]], dtype=D)
    kind = torch.tensor([0.0, 1.0], dtype=D)

    def fun(x, target, kind):
        quadratic = 0.5 * ((x - target) ** 2).sum(-1)
        wavy = ((x - target) ** 2).sum(-1) + torch.cos(3 * x).sum(-1) + 0.1 * (x**4).sum(-1)
        return torch.where(kind == 0, quadratic, wavy)

    x0 = torch.zeros(2, 3, dtype=D)
    trials: dict[int, list[int]] = {0: [], 1: []}

    def per_iteration(info):
        trials[info.problem].append(info.n_fun_grad)

    # The first search of each row starts at lr / |g|_1 = 1 for the quadratic: its exact minimiser along -g.
    options = {"line_search": "hager_zhang", "lr": 3.5, "max_step": math.inf}
    res = piazzi.minimize_batched(fun, x0, "hzcg", args=(target, kind), callback=per_iteration, options=options)
    assert_same(res, alone(fun, x0, (target, kind), "hzcg", options=options))
    steps = {i: [b - a for a, b in zip([1, *t], t, strict=False)] for i, t in trials.items()}
    assert steps[0][0] == 1  # the quadratic's first search: one trial, accepted
    assert max(steps[1]) > 1  # the other row's searches refine their intervals


def test_shuffled_and_chunked_batches_give_the_same_rows():
    x0, (a,) = rosenbrock_batch(B=7)
    options = {"max_iter": 300}
    res = piazzi.minimize_batched(rosenbrock, x0, args=(a,), options=options)
    order = list(range(7))
    random.Random(0).shuffle(order)
    shuffled = piazzi.minimize_batched(rosenbrock, x0[order], args=(a[order],), options=options)
    chunked = piazzi.minimize_batched(rosenbrock, x0, args=(a,), options=options, max_batch=3)
    for j, i in enumerate(order):
        assert torch.equal(shuffled.x[j], res.x[i]) and shuffled.n_fun_grad[j] == res.n_fun_grad[i]
    assert torch.equal(chunked.x, res.x) and torch.equal(chunked.n_fun, res.n_fun)


@pytest.mark.parametrize("value_fun", [False, True])
@pytest.mark.parametrize("method", ["lbfgs", "hzcg"])
def test_finished_rows_are_never_evaluated(method, value_fun):
    """Each problem's rows in the calls of fun and value_fun are exactly its counted evaluations, so a finished problem
    is never evaluated again; problem 0 starts at its minimiser (zero gradient) and is evaluated once."""
    if method == "hzcg" and value_fun:
        pytest.skip("hzcg takes no value_fun")
    x0, (a,) = rosenbrock_batch(B=5)
    x0[0] = 1.0  # the minimiser
    fun_rows, value_rows = torch.zeros(5, dtype=torch.long), torch.zeros(5, dtype=torch.long)

    def fun(x, a, ids):
        fun_rows.index_add_(0, ids, torch.ones_like(ids))
        return rosenbrock(x, a)

    def counted_value(x, a, ids):
        value_rows.index_add_(0, ids, torch.ones_like(ids))
        return rosenbrock(x, a)

    options = {"max_iter": 300, **({"value_fun": counted_value} if value_fun else {})}
    res = piazzi.minimize_batched(fun, x0, method, args=(a, torch.arange(5)), options=options)
    assert torch.equal(fun_rows + value_rows, res.n_fun_grad + res.n_fun)
    assert res.n_iter[0] == 0 and fun_rows[0] == 1 and res.message[0] == "gradient is zero"
    if value_fun:
        assert value_rows.sum() > 0


def test_deferred_gradients_take_one_backward_per_call():
    """With Armijo, each call of trials keeps its graph: the rows that accept get their gradients from one backward
    through it, so there are no more backward passes than calls of fun."""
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

    x0, args = rosenbrock_batch(B=8)
    res = piazzi.minimize_batched(fun, x0, args=args, options={"max_iter": 300})
    assert res.converged.all()
    assert len(backwards) <= len(calls)
    assert sum(backwards) <= sum(calls)  # a backward is through one call's graph, of the call's rows
    assert int(res.n_fun_grad.sum() + res.n_fun.sum()) == sum(calls)


def test_value_fun_aux_and_float32():
    x0, (a,) = rosenbrock_batch()

    def with_aux(x, a):
        loss = rosenbrock(x, a)
        return loss, {"half": 0.5 * loss, "x": x}

    options = {"max_iter": 300, "value_fun": rosenbrock}
    res = piazzi.minimize_batched(with_aux, x0, args=(a,), has_aux=True, options=options)
    singles = alone(with_aux, x0, (a,), has_aux=True, options=options)
    assert_same(res, singles)
    for i, single in enumerate(singles):
        assert torch.equal(res.aux[i]["half"], single.aux["half"]) and torch.equal(res.aux[i]["x"], single.aux["x"])
        assert not res.aux[i]["x"].requires_grad
    x32, a32 = x0.float(), a.float()
    res32 = piazzi.minimize_batched(rosenbrock, x32, args=(a32,), options={"max_iter": 300, "step_tol": 1e-4})
    assert res32.x.dtype == torch.float32 and res32.fun.dtype == torch.float32
    assert_same(res32, alone(rosenbrock, x32, (a32,), options={"max_iter": 300, "step_tol": 1e-4}))


@pytest.mark.parametrize("per_problem", [False, True])
def test_bounds_and_x_scale(per_problem):
    """L-BFGS-B with bounds and scales shared by all problems or one row per problem."""
    x0, (a,) = rosenbrock_batch()
    gen = torch.Generator().manual_seed(1)
    if per_problem:
        bounds = (-torch.rand(6, 4, generator=gen, dtype=D), torch.rand(6, 4, generator=gen, dtype=D))
        x_scale = 0.5 + torch.rand(6, 4, generator=gen, dtype=D)
    else:
        bounds, x_scale = (-0.5, 0.8), 2.0
    options = {"max_iter": 300}
    res = piazzi.minimize_batched(rosenbrock, x0, args=(a,), bounds=bounds, options=options)
    singles = alone(rosenbrock, x0, (a,), bounds=bounds, options=options)
    assert_same(res, singles)
    scaled = piazzi.minimize_batched(rosenbrock, x0, args=(a,), x_scale=x_scale, options=options)
    scaled_singles = alone(rosenbrock, x0, (a,), x_scale=x_scale, options=options)
    for i, single in enumerate(scaled_singles):  # the gradient is rescaled after the backward: to a tolerance
        torch.testing.assert_close(scaled.x[i], single.x, atol=1e-6, rtol=1e-6)
        assert scaled.converged[i] == single.converged
    both = piazzi.minimize_batched(
        rosenbrock, x0, args=(a,), bounds=bounds, x_scale=x_scale, options={**options, "line_search": "hager_zhang"}
    )
    assert both.converged.all()
    lb, ub = (torch.as_tensor(b, dtype=D).expand(6, 4) for b in bounds)
    assert bool(((both.x >= lb) & (both.x <= ub)).all())


def test_x_scale_rows_against_a_batch_of_one():
    """Per-problem scales: each row bit for bit as the same problem in a batch of one."""
    x0, (a,) = rosenbrock_batch()
    x_scale = 0.5 + torch.rand(6, 4, generator=torch.Generator().manual_seed(2), dtype=D)
    res = piazzi.minimize_batched(rosenbrock, x0, args=(a,), x_scale=x_scale, options={"max_iter": 300})
    for i in range(6):
        one = piazzi.minimize_batched(
            rosenbrock, x0[i : i + 1], args=(a[i : i + 1],), x_scale=x_scale[i : i + 1], options={"max_iter": 300}
        )
        assert torch.equal(res.x[i], one.x[0]) and res.n_fun_grad[i] == one.n_fun_grad[0]


@pytest.mark.parametrize("method", ["lbfgs", "bfgs", "hzcg"])
def test_registration_on_se3(method):
    """Rigid registrations, one per problem, on SE(3): the gradient of a call goes through one batched plus."""
    gen = torch.Generator().manual_seed(0)
    B = 4
    P = 5 * torch.randn(B, 20, 3, generator=gen, dtype=D) + torch.tensor([10.0, 8.0, -6.0], dtype=D)
    T = piazzi.se3_exp(torch.randn(B, 6, generator=gen, dtype=D))
    Q = P @ T[:, :3, :3].mT + T[:, None, :3, 3]

    def fun(X, P, Q):
        r = P @ X[:, :3, :3].mT + X[:, None, :3, 3] - Q
        return 0.5 * r.reshape(len(X), -1).square().sum(-1)

    x0 = torch.eye(4, dtype=D).expand(B, 4, 4).clone()
    M = piazzi.SE3()
    res = piazzi.minimize_batched(fun, x0, method, args=(P, Q), manifold=M, options={"max_iter": 2000})
    assert res.converged.all(), res.message
    torch.testing.assert_close(res.x, T, atol=1e-6, rtol=1e-6)
    # To a tolerance, not bit for bit: the batched plus and matmuls of SE(3) can round differently from one point at
    # a time (with the lowest supported PyTorch, 2.15, the rows end a few ulps from their single runs).
    singles = alone(fun, x0, (P, Q), method, manifold=M, options={"max_iter": 2000})
    torch.testing.assert_close(res.x, torch.stack([s.x for s in singles]), atol=1e-12, rtol=0)
    assert res.converged.tolist() == [s.converged for s in singles]


def test_callback_stops_one_problem_and_verbose_prints_rows():
    x0, args = rosenbrock_batch(B=3)
    seen = []

    def callback(info):
        seen.append((info.problem, info.iteration))
        info.x.add_(1.0)  # the callback's copy: the run must not change
        return info.problem == 1 and info.iteration == 2

    res = piazzi.minimize_batched(rosenbrock, x0, args=args, callback=callback, options={"max_iter": 300})
    assert res.message[1] == "stopped by callback" and res.n_iter[1] == 3
    assert res.converged[0] and res.converged[2]
    assert_same(res, [r if i != 1 else res.row(1) for i, r in enumerate(alone(rosenbrock, x0, args))])
    assert {p for p, _ in seen} == {0, 1, 2}
    out = io.StringIO()
    with redirect_stdout(out):
        piazzi.minimize_batched(rosenbrock, x0, args=args, verbose=True, options={"max_iter": 5})
    lines = out.getvalue().splitlines()
    assert lines[0].split()[0] == "problem" and sum("iter" in line for line in lines) == 1


def test_argument_errors():
    x0, args = rosenbrock_batch(B=2)
    with pytest.raises(ValueError, match="method must be one of"):
        piazzi.minimize_batched(rosenbrock, x0, "torchmin-bfgs", args=args)
    with pytest.raises(TypeError, match="x0 must be"):
        piazzi.minimize_batched(rosenbrock, [[0.0]], args=args)
    with pytest.raises(ValueError, match="at least one problem"):
        piazzi.minimize_batched(rosenbrock, x0[:0], args=(args[0][:0],))
    with pytest.raises(ValueError, match="leading dimension of size 2"):
        piazzi.minimize_batched(rosenbrock, x0, args=(torch.ones(3, dtype=D),))
    with pytest.raises(TypeError, match="not in options"):
        piazzi.minimize_batched(rosenbrock, x0, args=args, options={"bounds": (0, 1)})
    with pytest.raises(ValueError, match="bounds need method='lbfgs'"):
        piazzi.minimize_batched(rosenbrock, x0, "bfgs", args=args, bounds=(0, 1))
    with pytest.raises(ValueError, match="hzcg does not take a value_fun"):
        piazzi.minimize_batched(rosenbrock, x0, "hzcg", args=args, options={"value_fun": rosenbrock})
    with pytest.raises(ValueError, match=r"losses of shape \(2,\)"):
        piazzi.minimize_batched(lambda x, a: rosenbrock(x, a)[:, None], x0, args=args)
    with pytest.raises(ValueError, match="max_batch"):
        piazzi.minimize_batched(rosenbrock, x0, args=args, max_batch=0)
    with pytest.raises(ValueError, match="x_scale of shape"):
        piazzi.minimize_batched(rosenbrock, x0, args=args, x_scale=torch.ones(3, 4, dtype=D))


def test_non_finite_rows_stop_alone():
    """A problem whose start is not finite stops at once; its neighbours are solved as alone."""
    x0, (a,) = rosenbrock_batch(B=3)
    x0[1, 0] = math.nan
    res = piazzi.minimize_batched(rosenbrock, x0, args=(a,), options={"max_iter": 300})
    assert not res.converged[1] and res.n_iter[1] == 0 and res.n_fun_grad[1] == 1
    singles = alone(rosenbrock, x0, (a,), options={"max_iter": 300})
    assert_same(res, singles)


def test_bounds_as_rows_of_min_and_max():
    """Bounds as a tensor of (min, max) rows, shared (n, 2) or per problem (B, n, 2), as single runs take them."""
    x0, (a,) = rosenbrock_batch()
    shared = torch.tensor([[-0.5, 0.8]] * 4, dtype=D)
    per = torch.stack([shared * (1 + 0.1 * i) for i in range(6)])
    for rows, pair in ((shared, (shared[:, 0], shared[:, 1])), (per, (per[..., 0], per[..., 1]))):
        res = piazzi.minimize_batched(rosenbrock, x0, args=(a,), bounds=rows, options={"max_iter": 300})
        as_pair = piazzi.minimize_batched(rosenbrock, x0, args=(a,), bounds=pair, options={"max_iter": 300})
        assert torch.equal(res.x, as_pair.x) and torch.equal(res.n_fun_grad, as_pair.n_fun_grad)


def test_a_float64_state_on_mps_is_refused_before_any_evaluation():
    """As in the least-squares entry points: MPS has no float64, and the run says so up front."""

    def fun(x):
        raise AssertionError("not evaluated")

    with pytest.raises(ValueError, match="no float64"):
        piazzi.minimize_batched(fun, torch.zeros(2, 1, dtype=torch.float64), state_device="mps")
