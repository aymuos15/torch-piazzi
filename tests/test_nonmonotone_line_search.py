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
