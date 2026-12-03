"""The reference-loss searches retain matching points, costs and auxiliary outputs."""

import math

import pytest
import torch

import piazzi


def rosen(x):
    return 100 * (x[0].square() - x[1]).square() + (x[0] - 1).square()


@pytest.mark.parametrize("method", ["lbfgs", "bfgs"])
@pytest.mark.parametrize("search", ["gll", "zh_average"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_reference_bound_and_best_accepted_point(method, search, dtype):
    x0 = torch.tensor([-1.2, 1.0], dtype=dtype)
    accepted = []
    c1, window, eta = 1e-4, 10, 0.85

    def objective(x):
        return rosen(x), x

    def callback(info):
        accepted.append(info)
        # Stop on an increase to check that the result and final callback differ.
        return bool(info.fun > info.fun_start)

    result = piazzi.minimize(
        objective,
        x0,
        method,
        has_aux=True,
        callback=callback,
        options={"line_search": search, "gll_memory": window, "zh_eta": eta, "c1": c1},
    )
    history = [rosen(x0).item()]
    x, reference, q = x0, history[0], 1.0
    for info in accepted:
        if info.accepted:
            dx = info.x - x
            g = torch.func.grad(rosen)(x)
            bound = reference + c1 * (g @ dx).item()
            assert info.fun.item() <= bound + 8 * torch.finfo(dtype).eps * abs(reference)
            history.append(info.fun.item())
            if search == "gll":
                reference = max(history[-window:])
            else:
                q_new = 1 + eta * q
                reference, q = (eta * q * reference + info.fun.item()) / q_new, q_new
            x = info.x
        # The point returned is the latest one within rounding noise of the lowest loss.
        assert min(history) <= info.best_fun.item() <= min(history) + 8 * torch.finfo(dtype).eps * abs(min(history))
    assert accepted[-1].fun > accepted[-1].fun_start
    assert not result.converged and result.message == "stopped by callback"
    assert result.fun.item() == info.best_fun.item() < accepted[-1].fun.item()
    torch.testing.assert_close(result.aux, result.x)
    torch.testing.assert_close(rosen(result.x), result.fun)


@pytest.mark.parametrize(("search", "options"), [("gll", {"gll_memory": 1}), ("zh_average", {"zh_eta": 0.0})])
def test_degenerate_reference_is_identical_to_armijo(search, options):
    x0 = torch.tensor([-1.2, 1.0], dtype=torch.float64)
    reference = piazzi.lbfgs(rosen, x0)
    result = piazzi.lbfgs(rosen, x0, line_search=search, **options)
    assert torch.equal(reference.x, result.x) and torch.equal(reference.fun, result.fun)
    assert (reference.converged, reference.message, reference.n_iter, reference.n_fun, reference.n_fun_grad) == (
        result.converged,
        result.message,
        result.n_iter,
        result.n_fun,
        result.n_fun_grad,
    )


@pytest.mark.parametrize("search", ["gll", "zh_average"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_best_accepted_loss_is_kept_when_its_gradient_is_nonfinite(search, dtype):
    x0 = torch.ones(1, dtype=dtype)
    history = []

    def objective(x):
        return x.sqrt().sum(), x

    result = piazzi.lbfgs(objective, x0, line_search=search, lr=2.0, has_aux=True, callback=history.append)

    assert not result.converged and result.message == "gradient is not finite"
    assert result.fun.item() == 0 and result.x.item() == 0
    torch.testing.assert_close(result.aux, result.x)
    (trial,) = history
    assert trial.accepted and trial.fun.item() == trial.best_fun.item() == 0
    assert (result.n_fun, result.n_fun_grad) == (0, 2)


@pytest.mark.parametrize("search", ["gll", "zh_average"])
def test_stationarity_of_higher_loss_iterate_does_not_certify_the_best_point(search):
    def objective(point):
        x = point[0]
        t = x - 1
        # The first two unit steps go through (loss, gradient) = (10, -1), (1, -0.5), (2, 0).
        first = 10 - x + x.square() * (16.5 * x - 24.5)
        second = 1 - 0.5 * t + t.square() * (4 - 2.5 * t)
        return torch.where(x < 1, first, second)

    history = []
    result = piazzi.lbfgs(objective, torch.zeros(1, dtype=torch.float64), line_search=search, callback=history.append)

    assert history[-1].x.item() == 2 and history[-1].fun.item() == 2
    assert result.x.item() == 1 and result.fun.item() == 1
    assert not result.converged and result.message.startswith("gradient is zero at the last iterate")
    assert result.n_fun_grad == 3


@pytest.mark.parametrize("search", ["gll", "zh_average"])
@pytest.mark.parametrize("mode", ["deferred", "value_fun", "disagreement"])
def test_nonmonotone_backtracking_counts_and_checks_the_full_value(search, mode):
    x0 = torch.ones(1, dtype=torch.float64)
    history = []

    def objective(x):
        loss = x.square()
        if mode == "disagreement":
            # Keep the first trial at -2 unchanged, but make the backtrack to 0 uphill.
            loss = loss + 0.5 * (x - 1).square() * (x + 2).square()
        return loss.sum()

    def cheap_value(x):
        return objective(x) if mode == "value_fun" else x.new_zeros(())

    result = piazzi.lbfgs(
        objective,
        x0,
        line_search=search,
        lr=3.0,
        max_step=3.0,
        max_iter=1,
        value_fun=None if mode == "deferred" else cheap_value,
        callback=history.append,
    )

    (trial,) = history
    assert result.n_fun_grad == trial.n_fun_grad == 2
    if mode == "disagreement":
        assert not trial.accepted
        assert result.x.item() == result.fun.item() == 1
        assert result.n_fun == 2
        assert not result.converged and result.message == "value_fun disagrees with objective at accepted trial"
    else:
        assert trial.accepted and result.fun < 1
        assert result.n_fun == (1 if mode == "deferred" else 2)


@pytest.mark.parametrize("search", ["gll", "zh_average"])
@pytest.mark.parametrize("constraint", ["bounds", "manifold"])
def test_nonmonotone_backtracking_with_constraints(search, constraint):
    x0 = torch.tensor([0.0, 1.0], dtype=torch.float64)
    if constraint == "bounds":
        options = {"bounds": (0.0, 1.0)}
        expected = torch.ones_like(x0)
    else:
        options = {"manifold": piazzi.Subset(2, [1])}
        expected = torch.tensor([2.0, 1.0], dtype=x0.dtype)

    result = piazzi.lbfgs(lambda x: (x - 2).square().sum(), x0, line_search=search, **options)
    torch.testing.assert_close(result.x, expected)
    assert result.converged


def test_gll_memory_rejects_booleans():
    with pytest.raises(ValueError, match="gll_memory must be a positive integer"):
        piazzi.lbfgs(rosen, torch.tensor([-1.2, 1.0]), line_search="gll", gll_memory=True)


def rosen_residuals(x):
    return torch.stack([10 * (x[1] - x[0].square()), 1 - x[0]])


def rosen_cost(x):
    return 0.5 * rosen_residuals(x).square().sum()


@pytest.mark.parametrize("search", ["gll", "zh_average"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_gauss_newton_reference_bound_and_best_accepted_point(search, dtype):
    x0 = torch.tensor([-1.2, 1.0], dtype=dtype)
    infos = []
    c1, window, eta = 1e-4, 10, 0.85

    def callback(info):
        infos.append(info)
        return bool(info.fun > info.fun_start)  # stop on the first increase

    system = piazzi.residual_model(lambda x: (rosen_residuals(x), x), has_aux=True)
    result = piazzi.gauss_newton(
        system, x0, method="gn", has_aux=True, line_search=search, gll_memory=window, zh_eta=eta, callback=callback
    )
    history = [rosen_cost(x0).item()]
    x, reference, q = x0, history[0], 1.0
    for info in infos:
        assert info.accepted
        g = torch.func.grad(rosen_cost)(x)
        bound = reference + c1 * (g @ (info.x - x)).item()
        assert info.fun.item() <= bound + 8 * torch.finfo(dtype).eps * abs(reference)
        history.append(info.fun.item())
        if search == "gll":
            reference = max(history[-window:])
        else:
            q_new = 1 + eta * q
            reference, q = (eta * q * reference + info.fun.item()) / q_new, q_new
        x = info.x
        # The point returned is the latest one within rounding noise of the lowest loss.
        assert min(history) <= info.best_fun.item() <= min(history) + 8 * torch.finfo(dtype).eps * abs(min(history))
    assert infos[-1].fun > infos[-1].fun_start  # the search did step uphill
    assert not result.converged and result.message == "stopped by callback"
    assert result.fun.item() == info.best_fun.item() < infos[-1].fun.item()
    torch.testing.assert_close(result.aux, result.x)
    torch.testing.assert_close(rosen_cost(result.x), result.fun)


@pytest.mark.parametrize("search", ["gll", "zh_average"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_gauss_newton_nonmonotone_converges_with_fewer_evaluations(search, dtype):
    x0 = torch.tensor([-1.2, 1.0], dtype=dtype)
    armijo = piazzi.least_squares(rosen_residuals, x0, method="gn")
    result = piazzi.least_squares(rosen_residuals, x0, method="gn", line_search=search)
    assert result.converged, result.message
    torch.testing.assert_close(result.x, torch.ones_like(x0))
    assert result.n_system + result.n_fun < armijo.n_system + armijo.n_fun


@pytest.mark.parametrize(("search", "options"), [("gll", {"gll_memory": 1}), ("zh_average", {"zh_eta": 0.0})])
def test_gauss_newton_degenerate_reference_is_identical_to_armijo(search, options):
    x0 = torch.tensor([-1.2, 1.0], dtype=torch.float64)
    reference = piazzi.least_squares(rosen_residuals, x0, method="gn")
    result = piazzi.least_squares(rosen_residuals, x0, method="gn", line_search=search, **options)
    assert torch.equal(reference.x, result.x) and torch.equal(reference.fun, result.fun)
    assert (reference.converged, reference.message, reference.n_iter, reference.n_fun, reference.n_system) == (
        result.converged,
        result.message,
        result.n_iter,
        result.n_fun,
        result.n_system,
    )


@pytest.mark.parametrize("search", ["gll", "zh_average"])
def test_gauss_newton_checks_the_full_value_of_a_value_fun_trial(search):
    # The Gauss-Newton step from x = 1 goes to x = 3, a full evaluation that fails the bound. The backtrack to x = 2
    # is value-only: value_fun says 0, which passes, but the system's own loss there is 101, which must not be
    # accepted (the bound is the reference loss 4).
    def system(x):
        loss = (x - 3).square().sum() + 100 * (x > 1.5).to(x.dtype).sum()
        return loss, 2 * (x - 3), 2 * torch.eye(1, dtype=x.dtype)

    history = []
    result = piazzi.gauss_newton(
        system,
        torch.ones(1, dtype=torch.float64),
        method="gn",
        line_search=search,
        value_fun=lambda x: x.new_zeros(()),
        max_step=3.0,
        callback=history.append,
    )
    (trial,) = history
    assert not trial.accepted
    assert not result.converged and result.message == "value_fun disagrees with objective at accepted trial"
    assert result.x.item() == 1 and result.fun.item() == 4
    assert (result.n_system, result.n_fun) == (3, 1)


def test_gauss_newton_line_search_needs_gn():
    x0 = torch.tensor([-1.2, 1.0])
    with pytest.raises(ValueError, match="needs method='gn'"):
        piazzi.least_squares(rosen_residuals, x0, method="lm", line_search="gll")
    for method in ("dogleg", "trf"):
        with pytest.raises(ValueError, match="need method='gn'"):
            piazzi.least_squares(rosen_residuals, x0, method=method, line_search="gll")
    with pytest.raises(ValueError, match="line_search must be"):
        piazzi.least_squares(rosen_residuals, x0, method="gn", line_search="strong_wolfe")
    with pytest.raises(ValueError, match="zh_eta must be in"):
        piazzi.least_squares(rosen_residuals, x0, method="gn", line_search="zh_average", zh_eta=1.0)


def test_tracker_returns_a_later_iterate_that_ties_the_lowest_loss():
    from piazzi._line_search import NonmonotoneTracker

    def point(v):
        return torch.tensor([v]), torch.tensor(v, dtype=torch.float32)

    x, f = point(1.0)
    tracker = NonmonotoneTracker("gll", 10, 0.85, x, f, None)
    tracker.accept(*point(0.5), None)
    eps = torch.finfo(torch.float32).eps
    tracker.accept(*point(0.5 * (1 + 2 * eps)), None)  # ties 0.5 to working precision: the later point is kept
    assert tracker.point[1].item() == 0.5 * (1 + 2 * eps)
    tracker.accept(*point(0.6), None)  # higher by more than rounding noise: not kept
    assert tracker.point[1].item() == 0.5 * (1 + 2 * eps) and tracker.lowest == 0.5
    tracker.accept(*point(0.4), None)
    assert tracker.point[1].item() == pytest.approx(0.4)


def scripted_system(stages):
    """A 1-D ``system`` giving ``(loss, g, H)`` from the first stage ``(upper, loss, g, H)`` with ``x < upper``."""

    def system(x):
        _, loss, g, h = next(stage for stage in stages if x.item() < stage[0])
        return x.new_tensor(loss).sum(), x.new_tensor([g]), x.new_tensor([[h]])

    return system


@pytest.mark.parametrize("search", ["armijo", "gll", "zh_average"])
def test_gauss_newton_reference_is_never_below_the_current_loss(search):
    # From x = 0, an indefinite H gives a gradient step of 1e-6, below step_tol, which rises by less than rounding
    # noise and is accepted on the noise floor. The Zhang-Hager average then lies below the new loss, by about 5e-10.
    # The Gauss-Newton step that follows, to 1 + 1e-6, meets the monotone Armijo bound by a margin smaller than that:
    # judged against the average alone, it fails and the run ends with "line search failed"; judged against the
    # larger of the average and the current loss, it is accepted, and the gradient is zero there.
    f0 = 1e6
    f1 = f0 + 1e-9  # within 8 eps |f0| = 1.8e-9
    f2 = f1 - 1e-4  # the Armijo bound with gtd = -1
    system = scripted_system(
        [
            (5e-7, f0, -1e-6, -1.0),
            (1e-5, f1, -1.0, 1.0),
            (0.9, 2e6, 0.0, 1.0),  # every backtracked trial fails
            (1 + 2e-6, f2, 0.0, 1.0),
            (math.inf, 2e6, 0.0, 1.0),
        ]
    )
    result = piazzi.gauss_newton(
        system, torch.zeros(1, dtype=torch.float64), method="gn", line_search=search, gn_ridge=0.0
    )
    assert result.converged and result.message == "gradient is zero", result.message
    assert result.fun.item() == f2


@pytest.mark.parametrize("search", ["gll", "zh_average"])
def test_gauss_newton_stop_at_an_iterate_that_ties_the_lowest_loss_is_converged(search):
    # The second step rises from the lowest loss by two units in the last place, which the non-monotone bound allows,
    # and the gradient is zero there: that iterate ties the lowest loss to working precision, so it is returned and
    # the stop certifies it (before the tie rule, the earlier point was returned with converged=False).
    eps = torch.finfo(torch.float64).eps
    system = scripted_system(
        [(0.5, 10.0, -1.0, 1.0), (1.5, 1.0, -1.0, 1.0), (2.5, 1.0 + 2 * eps, 0.0, 1.0), (math.inf, 100.0, 0.0, 1.0)]
    )
    history = []
    result = piazzi.gauss_newton(
        system,
        torch.zeros(1, dtype=torch.float64),
        method="gn",
        line_search=search,
        gn_ridge=0.0,
        callback=history.append,
    )
    assert [info.x.item() for info in history] == [1.0, 2.0]
    assert history[-1].fun > history[-1].fun_start
    assert result.converged and result.message == "gradient is zero"
    assert result.x.item() == 2.0 and result.fun.item() == 1.0 + 2 * eps
