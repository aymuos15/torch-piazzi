"""``piazzi.minimize`` with a ``torch.optim.Optimizer`` subclass as ``method``."""

import math

import pytest
import torch
from problems import SCALAR_PROBLEMS, rosen

import piazzi

SCALAR_IDS = [p.name for p in SCALAR_PROBLEMS]
STRONG_WOLFE = {"line_search_fn": "strong_wolfe"}


def upstream_lbfgs(fun, x0, **options):
    """A single upstream ``LBFGS.step``: the final point, evaluation count and iterations."""
    x = x0.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([x], **options)
    evals = 0

    def closure():
        nonlocal evals
        evals += 1
        opt.zero_grad()
        loss = fun(x)
        loss.backward()
        return loss

    opt.step(closure)
    return x.detach(), evals, opt.state[x]["n_iter"]


@pytest.mark.parametrize(
    "x0",
    [
        torch.tensor([-1.2, 1.0], dtype=torch.float64),
        torch.tensor([1.0, 8.0], dtype=torch.float64),
        torch.zeros(10, dtype=torch.float64),
    ],
    ids=["rosen_2d", "rosen_2d_far", "rosen_10d"],
)
@pytest.mark.parametrize(
    "options", [STRONG_WOLFE, {**STRONG_WOLFE, "history_size": 5}, {}, {"lr": 0.1}], ids=["sw", "sw_h5", "fixed", "lr"]
)
@pytest.mark.parametrize("max_iter", [20, 200])
def test_lbfgs_matches_a_single_upstream_step(x0, options, max_iter):
    x_ref, evals_ref, iters_ref = upstream_lbfgs(rosen, x0, max_iter=max_iter, **options)
    res = piazzi.minimize(rosen, x0, method=torch.optim.LBFGS, options={"max_iter": max_iter, **options})
    # The result is the best point evaluated: the upstream final point unless a fixed-step run
    # (no line search) went through a better one on its way (here, a diverging one).
    assert torch.equal(res.x, x_ref) or ("line_search_fn" not in options and res.fun < rosen(x_ref))
    assert res.n_iter == iters_ref
    # Upstream does not evaluate the last point of a fixed-step run cut off by max_iter; piazzi
    # does, for result.fun. The point a line search accepts is not evaluated twice.
    extra = "line_search_fn" not in options and res.message == "max_iter reached"
    assert res.n_fun_grad == evals_ref + extra
    assert res.fun.item() == pytest.approx(rosen(res.x).item(), rel=1e-12)


@pytest.mark.parametrize("problem", SCALAR_PROBLEMS, ids=SCALAR_IDS)
def test_lbfgs_strong_wolfe_problems(problem):
    # Upstream's default tolerance_change (1e-9) stops at about 1e-5 from the minimiser.
    options = {"max_iter": 500, "tolerance_change": 1e-14, **STRONG_WOLFE}
    res = piazzi.minimize(problem.fun, problem.x0, method=torch.optim.LBFGS, options=options)
    assert res.converged, res.message
    assert res.x.shape == problem.x0.shape
    assert torch.allclose(res.x, problem.x_opt, atol=1e-5), res.x
    assert isinstance(res.raw, torch.optim.LBFGS)


def test_evaluations_are_counted_and_memoised():
    calls = 0

    def fun(x):
        nonlocal calls
        calls += 1
        return rosen(x)

    res = piazzi.minimize(
        fun, torch.tensor([-1.2, 1.0], dtype=torch.float64), method=torch.optim.LBFGS, options=STRONG_WOLFE
    )
    assert res.n_fun_grad == calls and res.n_fun == 0
    # One evaluation per iteration at the very least, and no re-evaluation of accepted points.
    assert res.n_iter < calls < res.n_iter + 20


def test_max_eval_is_a_budget_for_the_whole_run():
    res = piazzi.minimize(
        rosen, torch.zeros(10, dtype=torch.float64), method=torch.optim.LBFGS, options={"max_eval": 30, **STRONG_WOLFE}
    )
    assert res.message == "max_eval reached" and not res.converged
    assert 30 <= res.n_fun_grad < 30 + 25  # the last line search may overrun, as upstream


def test_gradient_below_tolerance_at_x0():
    res = piazzi.minimize(rosen, torch.ones(4, dtype=torch.float64), method=torch.optim.LBFGS, options=STRONG_WOLFE)
    assert res.converged and res.n_iter == 0 and res.n_fun_grad == 1


@pytest.mark.parametrize(
    ("optimizer", "options"),
    [(torch.optim.Adam, {"lr": 0.1}), (torch.optim.SGD, {"lr": 0.1, "momentum": 0.5}), (torch.optim.Rprop, {})],
)
def test_first_order_optimizers(optimizer, options):
    target = torch.tensor([[1.0, -2.0], [0.5, 3.0]], dtype=torch.float64)
    seen = []

    def fun(x):
        return ((x - target) ** 2).sum()

    res = piazzi.minimize(
        fun,
        torch.zeros(2, 2, dtype=torch.float64),
        method=optimizer,
        callback=lambda info: seen.append(info.x),
        options={"max_iter": 500, **options},
    )
    assert res.x.shape == (2, 2)
    assert torch.allclose(res.x, target, atol=1e-3), res.x
    # At most one evaluation per step plus the final point (a zero step, as when Rprop skips
    # one, reuses the last); the callback sees every iterate, unaliased.
    assert res.n_fun_grad <= res.n_iter + 1 and res.n_iter == len(seen)
    # The result is the best point evaluated, which may be an earlier iterate than the last (Rprop
    # overshoots by rounding noise at the end).
    assert any(torch.equal(x, res.x) for x in seen) and not torch.equal(seen[0], seen[-1])


@pytest.mark.parametrize("optimizer", [torch.optim.LBFGS, torch.optim.SGD])
def test_aux_float32_and_stop_by_callback(optimizer):
    # aux holds views of x; they must keep the values of the point they came from even
    # though the optimiser updates its parameter in place.
    def fun(x):
        return rosen(x), {"x": x, "first": x[0]}

    seen = []

    def callback(info):
        seen.append((info.x.clone(), info.aux))
        return info.iteration == 4

    options = STRONG_WOLFE if optimizer is torch.optim.LBFGS else {"lr": 1e-3}
    res = piazzi.minimize(
        fun, torch.tensor([-1.2, 1.0]), method=optimizer, has_aux=True, callback=callback, options=options
    )
    assert res.message == "stopped by callback" and res.n_iter == len(seen) == 5
    assert res.x.dtype == torch.float32
    assert all(torch.equal(aux["x"], x) and torch.equal(aux["first"], x[0]) for x, aux in seen)
    assert not torch.equal(seen[0][0], seen[-1][0])
    assert torch.equal(res.aux["x"], res.x) and res.aux["x"].data_ptr() != res.x.data_ptr()


def test_step_tol():
    res = piazzi.minimize(
        lambda x: (x**2).sum(),
        torch.ones(3, dtype=torch.float64),
        method=torch.optim.SGD,
        options={"lr": 0.1, "step_tol": 1e-3},
    )
    assert res.converged and res.message == "step below step_tol"


def test_step_tol_at_the_turn_of_an_oscillation_is_not_convergence():
    # Adam overshoots and turns round with a tiny step at a point 70 times worse than one it evaluated:
    # a step below step_tol there is no minimiser, and the result (the best point) must not claim one.
    res = piazzi.minimize(
        lambda x: (x**2).sum(),
        torch.ones(3, dtype=torch.float64),
        method=torch.optim.Adam,
        options={"lr": 0.1, "step_tol": 1e-3},
    )
    assert not res.converged and res.message.startswith("step below step_tol")
    assert res.fun.item() < 1e-3


def test_non_finite_values():
    res = piazzi.minimize(lambda x: x.sum() * math.nan, torch.ones(2, dtype=torch.float64), method=torch.optim.Adam)
    assert not res.converged and res.n_iter == 0 and res.message == "objective is not finite at x0"

    def fun(x):  # NaN beyond x = 1, minimiser at x = 3
        return ((x - 3) ** 2).sum() + torch.where(x > 1, math.nan, 0.0).sum()

    seen = []
    res = piazzi.minimize(
        fun, torch.zeros(1, dtype=torch.float64), method=torch.optim.SGD, callback=seen.append, options={"lr": 0.5}
    )
    # The step to x = 3 gives NaN: the run stops at the last finite point, and the callback
    # sees that iteration as rejected, with the NaN evaluation counted.
    assert res.message == "non-finite value" and not res.converged
    assert torch.equal(res.x, torch.zeros(1, dtype=torch.float64)) and res.fun.item() == 9.0
    assert len(seen) == res.n_iter == 1 and not seen[0].accepted
    assert torch.equal(seen[0].x, res.x) and seen[0].n_fun_grad == res.n_fun_grad == 2


def test_method_must_be_a_name_or_an_optimizer_class():
    x = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    with pytest.raises(TypeError, match="not an instance"):
        piazzi.minimize(rosen, torch.zeros(2, dtype=torch.float64), method=torch.optim.LBFGS([x]))


def test_max_eval_needs_lbfgs():
    with pytest.raises(ValueError, match="max_eval"):
        piazzi.minimize(rosen, torch.zeros(2, dtype=torch.float64), method=torch.optim.Adam, options={"max_eval": 10})


@pytest.mark.parametrize("lr", [0.5, 1.2, 3.0])
def test_result_is_the_best_point_evaluated(lr):
    """Adam is not monotone: the result is the best point it evaluated, not its last (#63)."""
    vals, pts, bests = [], [], []

    def callback(info):
        vals.append(info.fun.item())
        pts.append(info.x)
        bests.append(info.best_fun.item())

    x0 = torch.tensor([1.0, -2.0], dtype=torch.float64)
    res = piazzi.minimize(
        lambda x: (x**2).sum(), x0, torch.optim.Adam, options={"lr": lr, "max_iter": 40}, callback=callback
    )
    assert res.fun.item() == min([*vals, (x0**2).sum().item()])
    # info.best_fun is the running minimum, and ends at the result.
    running = [min([(x0**2).sum().item(), *vals[: i + 1]]) for i in range(len(vals))]
    assert bests == running and bests[-1] == res.fun.item()
    assert res.fun.item() <= vals[-1]
    assert lr != 1.2 or res.fun.item() < vals[-1] / 100  # the last iterate is much worse than the best
    assert torch.equal(res.fun, (res.x**2).sum())
    # No evaluation was added to find it, and the result owns its tensors.
    assert res.n_fun_grad <= res.n_iter + 1
    res.x.zero_()  # the result does not alias what the callback saw
    assert all(p.abs().max() > 0 for p in pts)


def test_best_point_returns_its_aux():
    def fun(x):
        return (x**2).sum(), x * 10  # aux is a function of the point it came from

    res = piazzi.minimize(
        fun,
        torch.tensor([1.0, -2.0], dtype=torch.float64),
        torch.optim.Adam,
        has_aux=True,
        options={"lr": 1.2, "max_iter": 40},
    )
    assert torch.equal(res.aux, res.x * 10)


def test_best_fun_defaults_to_fun_for_monotone_solvers():
    seen = []
    piazzi.lbfgs(rosen, torch.tensor([-1.2, 1.0], dtype=torch.float64), max_iter=5, callback=seen.append)
    assert seen and all(torch.equal(i.best_fun, i.fun) for i in seen)


class Scripted(torch.optim.Optimizer):
    """Moves the parameter through a fixed list of points, one per step."""

    def __init__(self, params, points):
        super().__init__(params, {})
        self.points = iter(points)

    def step(self, closure=None):
        loss = closure() if closure is not None else None
        with torch.no_grad():
            self.param_groups[0]["params"][0].copy_(torch.tensor(next(self.points), dtype=torch.float64))
        return loss


def test_converged_is_not_reported_away_from_the_tested_point():
    """A step test judged at the last iterate vouches for the best point only if it is within step_tol (#63)."""
    x0 = torch.tensor([5.0], dtype=torch.float64)

    def run(points):
        return piazzi.minimize(
            lambda x: (x**2).sum(), x0, Scripted, options={"points": points, "max_iter": 10, "step_tol": 1e-3}
        )

    far = run([[0.0], [4.0], [4.0005]])  # best (0) is far from the last iterate, whose step is tiny
    assert far.x.item() == 0.0 and not far.converged and "not the best point evaluated" in far.message
    near = run([[1.0], [1.0004], [1.0007]])  # the best point is within step_tol of the last iterate
    assert near.x.item() == 1.0 and near.converged and near.message == "step below step_tol"


def undefined_far_away(kind):
    """``(x - 0.1)^2`` with a non-finite value, ``inf`` value or NaN gradient where ``x < -0.5`` (#62)."""

    def fun(x):
        v = ((x - 0.1) ** 2).sum()
        bad = x.min() < -0.5
        if kind == "nan":
            return torch.where(bad, torch.full_like(v, math.nan), v)
        if kind == "inf":
            return torch.where(bad, torch.full_like(v, math.inf), v)
        if bad:  # finite value, NaN gradient: sqrt has an infinite slope at 0, times the zero slope of x * 0
            return v + torch.sqrt((x * 0).sum())
        return v

    return fun


@pytest.mark.parametrize("kind", ["nan", "inf", "nan_gradient"])
@pytest.mark.parametrize("lr", [10.0, 3.0, 1.0])
def test_lbfgs_strong_wolfe_survives_a_non_finite_trial_point(kind, lr):
    """torch's strong Wolfe search raises an IndexError on NaN; piazzi ends the run cleanly (#62)."""
    fun, x0 = undefined_far_away(kind), torch.tensor([1.0], dtype=torch.float64)
    res = piazzi.minimize(fun, x0, torch.optim.LBFGS, options={"line_search_fn": "strong_wolfe", "lr": lr})
    assert torch.isfinite(res.x).all() and torch.isfinite(res.fun)
    assert res.fun <= fun(x0)
    if res.converged:
        assert res.x.item() == pytest.approx(0.1, abs=1e-4), res.message
    else:
        assert res.message
    assert res.n_fun_grad <= 100


def test_lbfgs_strong_wolfe_recovers_from_an_undefined_first_trial():
    res = piazzi.minimize(
        undefined_far_away("nan"),
        torch.tensor([1.0], dtype=torch.float64),
        torch.optim.LBFGS,
        options={"line_search_fn": "strong_wolfe", "lr": 10.0},
    )
    assert res.converged and res.x.item() == pytest.approx(0.1, abs=1e-6)


def test_lbfgs_strong_wolfe_failed_search_is_not_convergence():
    # Undefined everywhere but at x0: the search gives up without moving. The zero step must not be reported
    # as "step below tolerance_change".
    def fun(x):
        v = ((x - 0.1) ** 2).sum()
        return v if x.item() == 1.0 else v * math.nan

    res = piazzi.minimize(
        fun, torch.tensor([1.0], dtype=torch.float64), torch.optim.LBFGS, options={"line_search_fn": "strong_wolfe"}
    )
    assert not res.converged and res.message == "line search failed: non-finite value"
    assert res.x.item() == 1.0


@pytest.mark.parametrize("kind", ["nan", "inf", "nan_gradient"])
def test_first_order_optimisers_step_onto_a_non_finite_point(kind):
    res = piazzi.minimize(
        undefined_far_away(kind), torch.tensor([1.0], dtype=torch.float64), torch.optim.SGD, options={"lr": 5.0}
    )
    assert not res.converged and res.message == "non-finite value"
    assert torch.isfinite(res.x).all() and res.x.item() == 1.0


class Failing(torch.optim.Optimizer):
    """Takes one real step, then raises on the second, like an optimiser with a bug of its own.

    With ``bad_point`` set, the failing step first evaluates the objective at a point where it is NaN.
    """

    def __init__(self, params, bad_point=None):
        super().__init__(params, {})
        self.n = 0
        self.bad_point = bad_point

    def step(self, closure=None):
        closure()
        self.n += 1
        param = self.param_groups[0]["params"][0]
        if self.n == 2:
            if self.bad_point is not None:
                with torch.no_grad():
                    param.fill_(self.bad_point)
                closure()
            raise RuntimeError("boom")
        with torch.no_grad():
            param.mul_(0.5)


def nan_below_one(x):
    return (x**2).sum() * (1.0 if x.min() >= 1.0 else math.nan)


def test_an_exception_from_the_optimiser_after_a_non_finite_point_ends_the_run_at_the_best_point():
    res = piazzi.minimize(
        nan_below_one, torch.tensor([4.0], dtype=torch.float64), Failing, options={"bad_point": 0.5, "max_iter": 10}
    )
    assert not res.converged and res.message == "optimiser raised RuntimeError: boom"
    assert res.x.item() == 2.0 and res.fun.item() == 4.0  # the best point evaluated, after one halving


def test_an_exception_from_the_optimiser_with_no_non_finite_point_propagates():
    # A bug or a wrong option of the optimiser is the caller's to see, not a result at x0.
    with pytest.raises(RuntimeError, match="boom"):
        piazzi.minimize(lambda x: (x**2).sum(), torch.tensor([4.0], dtype=torch.float64), Failing)


def test_an_exception_from_fun_propagates():
    def fun(x):
        if x.item() < 3.0:
            raise ValueError("bad point")
        return (x**2).sum()

    with pytest.raises(ValueError, match="bad point"):
        piazzi.minimize(fun, torch.tensor([4.0], dtype=torch.float64), Failing)


def test_fun_is_never_called_at_a_non_finite_point_and_the_budget_is_kept():
    seen = []

    def fun(x):
        seen.append(x.detach().clone())
        return undefined_far_away("nan")(x)

    res = piazzi.minimize(
        fun,
        torch.tensor([1.0], dtype=torch.float64),
        torch.optim.LBFGS,
        options={"line_search_fn": "strong_wolfe", "lr": 10.0},
    )
    assert all(torch.isfinite(x).all() for x in seen)
    assert res.n_fun_grad == len(seen) and res.n_fun_grad < 30  # torch's own budget is 125 here


def test_a_tiny_step_after_non_finite_trials_is_not_convergence():
    # The objective is undefined from 5e-9 to the left of x0: the line search shrinks until the trial is finite
    # again and accepts a step of 4e-9, below tolerance_change (1e-6 here), at a point whose gradient is 1.6.
    x0 = 1.0

    def fun(x):
        v = ((x - 0.1) ** 2).sum()
        return v * math.nan if x.item() < x0 - 5e-9 else v

    res = piazzi.minimize(
        fun,
        torch.tensor([x0], dtype=torch.float64),
        torch.optim.LBFGS,
        options={"line_search_fn": "strong_wolfe", "tolerance_change": 1e-6},
    )
    assert not res.converged and res.message == "line search failed: non-finite value"
    assert 0 < x0 - res.x.item() < 5e-9


def test_nan_gradient_point_reports_its_true_value_to_the_callback():
    values = []
    piazzi.minimize(
        undefined_far_away("nan_gradient"),
        torch.tensor([1.0], dtype=torch.float64),
        torch.optim.SGD,
        options={"lr": 5.0},
        callback=lambda info: values.append(info.fun.item()),
    )
    assert all(math.isfinite(v) for v in values)  # the point with a NaN gradient is never an iterate reported


def test_penalty_does_not_overflow_in_float32():
    # Near the top of the float32 range 10 * (abs(f) + 1) would be inf, which torch turns into a NaN step.
    def fun(x):
        v = ((x - 0.1) ** 2).sum() * 1e38
        return v * math.nan if x.min() < -0.5 else v

    res = piazzi.minimize(
        fun, torch.tensor([1.0]), torch.optim.LBFGS, options={"line_search_fn": "strong_wolfe", "lr": 10.0}
    )
    assert torch.isfinite(res.x).all() and torch.isfinite(res.fun)
