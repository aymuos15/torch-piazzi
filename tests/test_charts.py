"""Fixed-anchor backends agree with explicit tangent-coordinate objectives."""

import inspect
from importlib.util import find_spec

import numpy as np
import pytest
import torch

import piazzi


@pytest.mark.parametrize(
    "backend",
    [
        "torch",
        "BFGS",
        "Nelder-Mead",
        "trust-krylov",
        "scipy-least-squares",
        "torchmin-l-bfgs",
        "torchmin-trust-exact",
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA"))]
)
def test_fixed_anchor_backends_match_an_explicit_retraction(backend, dtype, device):
    manifold = piazzi.SE3()
    x0 = torch.eye(4, dtype=dtype, device=device)
    scale = x0.new_tensor([0.5, 2.0, 1.0, 0.5, 1.0, 2.0])
    target = manifold.plus(x0.reshape(-1), x0.new_tensor([0.3, -0.2, 0.1, 0.1, 0.05, -0.15])).reshape_as(x0)
    seen = []

    def point(delta):
        return manifold.plus(x0.reshape(-1), delta * scale).reshape_as(x0)

    def objective(T):
        assert T.shape == x0.shape and T.dtype == dtype and T.device == x0.device
        residual = T - target
        least_squares = backend == "scipy-least-squares"
        value = residual if least_squares else 0.5 * residual.square().sum()
        return value, {"point": T}

    if backend == "torch":
        solve = piazzi.minimize
        options = {"method": torch.optim.LBFGS, "options": {"line_search_fn": "strong_wolfe", "max_iter": 100}}
        callback = seen.append
    elif backend.startswith("torchmin-"):
        if find_spec("torchmin") is None:
            pytest.skip("pytorch-minimize is not installed")
        solve, options, callback = piazzi.minimize, {"method": backend}, seen.append
        if backend == "torchmin-l-bfgs":
            options["options"] = {"xtol": 1e-11}
    else:
        scipy_optimize = pytest.importorskip("scipy.optimize")
        import piazzi.scipy as pzs

        solve = pzs.least_squares if backend == "scipy-least-squares" else pzs.minimize
        options = {} if backend == "scipy-least-squares" else {"method": backend}
        if backend == "Nelder-Mead":
            # The simplex the wrapper uses by default in a chart (5 % of the coordinates' unit size), given
            # explicitly so that the reference, which starts at zero too, takes the same path.
            simplex = np.vstack([np.zeros(6), 0.05 * np.eye(6)])
            options["options"] = {"xatol": 1e-6, "maxiter": 2000, "initial_simplex": simplex}
        scipy_solver = scipy_optimize.least_squares if backend == "scipy-least-squares" else scipy_optimize.minimize
        callback = seen.append if "callback" in inspect.signature(scipy_solver).parameters else None
    result = solve(objective, x0, manifold=manifold, x_scale=scale, callback=callback, has_aux=True, **options)
    if backend == "scipy-least-squares":
        # SciPy's least_squares has an x_scale of its own, which the wrapper passes on: the chart is unscaled.
        def unscaled(delta):
            return manifold.plus(x0.reshape(-1), delta).reshape_as(x0)

        reference = solve(lambda delta: objective(unscaled(delta)), x0.new_zeros(6), has_aux=True, x_scale=scale)
        torch.testing.assert_close(result.x, unscaled(reference.x))
    else:
        reference = solve(lambda delta: objective(point(delta)), x0.new_zeros(6), has_aux=True, **options)
        torch.testing.assert_close(result.x, point(reference.x))
    assert (result.n_fun_grad, result.n_fun, result.n_system) == (
        reference.n_fun_grad,
        reference.n_fun,
        reference.n_system,
    )
    if backend == "trust-krylov":
        assert result.raw.nhev == reference.raw.nhev
    assert torch.allclose(result.x, target, atol=1e-4, rtol=0)
    torch.testing.assert_close(result.aux["point"], result.x)
    assert all(info.x.shape == x0.shape for info in seen)
    if backend != "torch":
        assert result.raw.x.shape == (6,)


def test_torch_fixed_anchor_requires_a_free_parameter():
    manifold = piazzi.Subset(2, [0, 1])
    with pytest.raises(ValueError, match="at least one free parameter"):
        piazzi.minimize(torch.sum, torch.ones(2), torch.optim.Adam, manifold=manifold)


@pytest.mark.parametrize("backend", ["minimize", "least_squares"])
@pytest.mark.parametrize("option", ["bounds", "jac"])
def test_scipy_rejects_ambient_options_in_a_tangent_chart(backend, option):
    pytest.importorskip("scipy.optimize")
    import piazzi.scipy

    solve = getattr(piazzi.scipy, backend)
    x0 = torch.eye(4)
    options = {"bounds": (-1.0, 1.0)} if option == "bounds" else {"jac": torch.sum}
    message = "bounds" if option == "bounds" else "autodiff or finite differences"
    with pytest.raises(ValueError, match=message):
        solve(torch.sum, x0, manifold=piazzi.SE3(), **options)


def test_scipy_nelder_mead_in_a_chart_starts_from_a_unit_sized_simplex():
    # Regression: in the chart, delta starts at zero, where SciPy's default simplex is 0.00025 wide; in float32
    # Nelder-Mead then stalled 5e-3 from the minimiser on Linux. The wrapper's default is 5 % of a unit step.
    pytest.importorskip("scipy.optimize")
    import piazzi.scipy as pzs

    manifold = piazzi.SE3()
    x0 = torch.eye(4)
    target = manifold.plus(x0.reshape(-1), x0.new_tensor([0.3, -0.2, 0.1, 0.1, 0.05, -0.15])).reshape_as(x0)

    def fun(T):
        return 0.5 * (T - target).square().sum()

    options = {"xatol": 1e-6, "maxiter": 2000}
    res = pzs.minimize(fun, x0, "Nelder-Mead", manifold=manifold, options=options)
    simplex = np.vstack([np.zeros(6), 0.05 * np.eye(6)])
    ref = pzs.minimize(fun, x0, "Nelder-Mead", manifold=manifold, options={**options, "initial_simplex": simplex})
    assert torch.equal(res.x, ref.x) and res.n_fun == ref.n_fun
    assert res.converged and torch.allclose(res.x, target, atol=1e-4, rtol=0)


@pytest.mark.parametrize("method", ["torch-lbfgs", "torch-adam", "torchmin-bfgs", "torchmin-trust-exact", "lbfgs"])
def test_x_scale_on_plain_vectors_is_an_exact_change_of_variables(method):
    # Backends with no x_scale of their own work in y = x / x_scale, with x = x0 + x_scale * (y - y0): the run must
    # be the one on that objective in y, and fun must receive x0 itself first. (The native lbfgs, which scales its
    # tangent steps instead, is here to check that the capability test lets it through.)
    if method.startswith("torchmin-") and find_spec("torchmin") is None:
        pytest.skip("pytorch-minimize is not installed")
    x0 = torch.tensor([-1.2, 1.0], dtype=torch.float64)
    scale = torch.tensor([10.0, 0.1], dtype=torch.float64)

    def rosen(x):
        return 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2

    seen = []

    def recording(x):
        seen.append(x.detach().clone())
        return rosen(x)

    if method == "torch-lbfgs":
        solver, options = torch.optim.LBFGS, {"line_search_fn": "strong_wolfe", "max_iter": 200}
    elif method == "torch-adam":
        solver, options = torch.optim.Adam, {"lr": 1e-2, "max_iter": 50}
    else:
        solver, options = method, {}
    res = piazzi.minimize(recording, x0, solver, x_scale=scale, options=options)
    if method == "lbfgs":
        assert res.converged
        return
    y0 = x0 / scale
    ref = piazzi.minimize(lambda y: rosen(x0 + scale * (y - y0)), y0, solver, options=options)
    assert torch.equal(seen[0], x0)
    torch.testing.assert_close(res.x, x0 + scale * (ref.x - y0))
    assert (res.n_iter, res.n_fun_grad) == (ref.n_iter, ref.n_fun_grad)


def test_minimize_rejects_x_scale_for_a_method_without_it():
    def plain(fun, x0, *, has_aux, callback):
        raise AssertionError("not called")

    piazzi.MINIMIZE_METHODS["plain_x_scale_test"] = plain
    try:
        with pytest.raises(ValueError, match="x_scale= is not supported"):
            piazzi.minimize(torch.sum, torch.ones(2), "plain_x_scale_test", x_scale=2.0)
    finally:
        del piazzi.MINIMIZE_METHODS["plain_x_scale_test"]
