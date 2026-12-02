"""The reference-loss searches retain matching points, costs and auxiliary outputs."""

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
        assert info.best_fun.item() == min(history)
    assert accepted[-1].fun > accepted[-1].fun_start
    assert not result.converged and result.message == "stopped by callback"
    assert result.fun.item() == min(history) < accepted[-1].fun.item()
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
