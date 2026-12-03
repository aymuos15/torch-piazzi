"""Evaluation counts in ``IterationInfo``, and what ``lbfgs``'s line search evaluates."""

import itertools
import weakref

import pytest
import torch
from problems import fun_rosenbrock, rosen

import piazzi

X0 = torch.tensor([-1.2, 1.0], dtype=torch.float64)

RUNS = {
    "lbfgs": (rosen, lambda f, cb: piazzi.minimize(f, X0, callback=cb, options={"max_iter": 200})),
    "torch_lbfgs": (
        rosen,
        lambda f, cb: piazzi.minimize(
            f, X0, method=torch.optim.LBFGS, callback=cb, options={"line_search_fn": "strong_wolfe"}
        ),
    ),
    "torch_adam": (rosen, lambda f, cb: piazzi.minimize(f, X0, method=torch.optim.Adam, callback=cb)),
    "bfgs": (rosen, lambda f, cb: piazzi.minimize(f, X0, method="bfgs", callback=cb, options={"max_iter": 200})),
    "hzcg": (rosen, lambda f, cb: piazzi.minimize(f, X0, method="hzcg", callback=cb, options={"max_iter": 200})),
    "gn": (fun_rosenbrock, lambda f, cb: piazzi.least_squares(f, X0, method="gn", callback=cb, step_tol=1e-10)),
    "lm": (fun_rosenbrock, lambda f, cb: piazzi.least_squares(f, X0, method="lm", callback=cb, step_tol=1e-10)),
    "dogleg": (
        fun_rosenbrock,
        lambda f, cb: piazzi.least_squares(f, X0, method="dogleg", callback=cb, step_tol=1e-10),
    ),
    "trf": (fun_rosenbrock, lambda f, cb: piazzi.least_squares(f, X0, method="trf", callback=cb, step_tol=1e-10)),
}

# The SciPy wrappers: SciPy decides when to call back, so n_iter need not match the number of callbacks. No
# Hessian-vector products: they reuse the gradient's graph and count in n_system without calling fun.
SCIPY_RUNS = {
    "BFGS": (rosen, lambda f, cb: piazzi.scipy.minimize(f, X0, method="BFGS", callback=cb)),
    "L-BFGS-B": (rosen, lambda f, cb: piazzi.scipy.minimize(f, X0, method="L-BFGS-B", callback=cb)),
    "Nelder-Mead": (rosen, lambda f, cb: piazzi.scipy.minimize(f, X0, method="Nelder-Mead", callback=cb)),
    "Powell": (rosen, lambda f, cb: piazzi.scipy.minimize(f, X0, method="Powell", callback=cb)),
    "COBYLA": (rosen, lambda f, cb: piazzi.scipy.minimize(f, X0, method="COBYLA", callback=cb)),
    "COBYQA": (rosen, lambda f, cb: piazzi.scipy.minimize(f, X0, method="COBYQA", callback=cb)),
    "least_squares trf": (fun_rosenbrock, lambda f, cb: piazzi.scipy.least_squares(f, X0, callback=cb)),
}
DERIVATIVE_FREE = {"Nelder-Mead", "Powell", "COBYLA", "COBYQA"}


@pytest.mark.parametrize("name", RUNS)
def test_counts_match_calls_so_far(name):
    fun, run = RUNS[name]
    calls = 0
    seen = []

    def counted(x):
        nonlocal calls
        calls += 1
        return fun(x)

    def callback(info):
        seen.append((calls, info.n_fun_grad + info.n_fun + info.n_system, info))

    res = run(counted, callback)
    assert len(seen) == res.n_iter > 1
    # Every call to fun is one evaluation (a Jacobian is one vectorised call), counted by kind.
    assert all(expected == counted_so_far for expected, counted_so_far, _ in seen)
    last = seen[-1][2]
    assert (last.n_fun_grad, last.n_fun, last.n_system) == (res.n_fun_grad, res.n_fun, res.n_system)
    totals = [total for _, total, _ in seen]
    assert totals == sorted(totals)


@pytest.mark.parametrize("name", SCIPY_RUNS)
def test_scipy_counts_match_calls_so_far(name):
    pytest.importorskip("scipy")
    import piazzi.scipy  # noqa: F401  (registers the wrappers)

    if name == "COBYQA":
        pytest.importorskip("scipy", minversion="1.14")  # COBYQA came in SciPy 1.14
    if name.startswith("least_squares"):
        pytest.importorskip("scipy", minversion="1.16")  # least_squares takes a callback from SciPy 1.16
    fun, run = SCIPY_RUNS[name]
    calls, seen = [], []

    def counted(x):
        calls.append(torch.is_grad_enabled())
        return fun(x)

    def callback(info):
        seen.append((len(calls), info.n_fun_grad + info.n_fun + info.n_system))

    res = run(counted, callback)
    assert len(seen) > 1
    assert all(expected == counted_so_far for expected, counted_so_far in seen)
    totals = [total for _, total in seen]
    assert totals == sorted(totals) and totals[-1] <= res.n_fun_grad + res.n_fun + res.n_system
    if name in DERIVATIVE_FREE:
        # Value only, without autograd, and every call counted, the final point's included.
        assert res.n_fun_grad == res.n_system == 0 and res.n_fun == len(calls)
        assert not any(calls)
    else:
        # The other wrappers evaluate SciPy's final x once more, uncounted, if SciPy did not end there.
        assert len(calls) - (res.n_fun_grad + res.n_fun + res.n_system) in (0, 1)


@pytest.mark.parametrize(
    ("weights", "expected"),
    [({}, 4 + 2 * 10 + 3 * 2), ({"fun": 0.5, "fun_grad": 1.0, "system": 0.0}, 2 + 10), ({"system": 7.0}, 4 + 20 + 14)],
)
def test_evaluation_cost_weighs_the_counts(weights, expected):
    x = torch.zeros(2, dtype=torch.float32)
    info = piazzi.IterationInfo(0, x, x.sum(), x.sum(), None, True, n_fun_grad=10, n_fun=4, n_system=2)
    res = piazzi.OptimizeResult(x, x.sum(), None, 3, n_fun_grad=10, n_fun=4, n_system=2)
    assert info.evaluation_cost(**weights) == res.evaluation_cost(**weights) == expected
    assert isinstance(res.evaluation_cost(**weights), float)


def test_evaluation_cost_follows_a_run():
    # The cost in a callback grows with the run and ends at the result's.
    costs = []
    res = piazzi.minimize(rosen, X0, callback=lambda info: costs.append(info.evaluation_cost()))
    assert costs == sorted(costs) and costs[-1] == res.evaluation_cost() == res.n_fun + 2 * res.n_fun_grad


@pytest.mark.parametrize("x0", [X0, X0.repeat(5)], ids=["2d", "10d"])
def test_lbfgs_backward_only_at_accepted_points(x0):
    """The line search keeps each trial's graph and runs the backward pass only on acceptance."""
    points, backwards = [], []

    def fun(x):
        points.append(x.detach().clone())
        if x.requires_grad:
            x.register_hook(backwards.append)  # runs once per backward pass through x
        return rosen(x)

    res = piazzi.minimize(fun, x0, options={"max_iter": 500})
    assert res.converged and res.n_fun > 0  # the line search did backtrack
    assert len(backwards) == res.n_fun_grad == res.n_iter + 1  # x0, then one per accepted step
    assert len(points) == res.n_fun_grad + res.n_fun
    assert not any(torch.equal(a, b) for a, b in itertools.pairwise(points))


def test_lbfgs_value_fun_counts():
    """With a value_fun, backtracking uses it; an accepted backtracked point costs one more fun call."""
    calls = {"fun": 0, "value": 0}

    def fun(x):
        calls["fun"] += 1
        return rosen(x)

    def value_fun(x):
        calls["value"] += 1
        return rosen(x)

    res = piazzi.minimize(fun, X0, options={"max_iter": 500, "value_fun": value_fun})
    ref = piazzi.minimize(rosen, X0, options={"max_iter": 500})
    assert torch.equal(res.x, ref.x)
    # A rejected first trial is a call to fun counted as value-only, since its backward pass
    # never runs; backtracking calls value_fun, and an accepted backtracked point calls fun.
    assert calls["value"] > 0
    assert calls["fun"] + calls["value"] == res.n_fun_grad + res.n_fun


def test_lbfgs_frees_rejected_graphs():
    """No earlier trial's graph is still alive when the next evaluation starts."""
    losses, alive_at_call = [], []

    def fun(x):
        alive_at_call.append(sum(ref() is not None for ref in losses))
        loss = rosen(x)
        losses.append(weakref.ref(loss))  # the graph lives as long as the loss tensor
        return loss

    res = piazzi.minimize(fun, X0, options={"max_iter": 500})
    assert res.n_fun > 0 and max(alive_at_call) == 0
