"""Fixed-anchor backends agree with explicit tangent-coordinate objectives."""

import inspect
from importlib import import_module
from importlib.util import find_spec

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
        "pypose-gn",
        "pypose-lm",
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
        least_squares = backend == "scipy-least-squares" or backend.startswith("pypose-")
        value = residual if least_squares else 0.5 * residual.square().sum()
        return value, {"point": T}

    if backend == "torch":
        solve = piazzi.minimize
        options = {"method": torch.optim.LBFGS, "options": {"line_search_fn": "strong_wolfe", "max_iter": 100}}
        callback = seen.append
    elif backend.startswith("pypose-"):
        if find_spec("pypose") is None:
            pytest.skip("PyPose is not installed")
        from piazzi.pypose import least_squares

        solve, options, callback = least_squares, {"method": backend.removeprefix("pypose-")}, seen.append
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
            options["options"] = {"xatol": 1e-6, "maxiter": 2000}
        scipy_solver = scipy_optimize.least_squares if backend == "scipy-least-squares" else scipy_optimize.minimize
        callback = seen.append if "callback" in inspect.signature(scipy_solver).parameters else None
    result = solve(objective, x0, manifold=manifold, x_scale=scale, callback=callback, has_aux=True, **options)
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
    if backend != "torch" and not backend.startswith("pypose-"):
        assert result.raw.x.shape == (6,)


def test_pypose_preserves_native_lie_tensor_updates():
    if find_spec("pypose") is None:
        pytest.skip("PyPose is not installed")
    from piazzi.pypose import least_squares

    pp = import_module("pypose")

    x0 = pp.identity_SE3()
    result = least_squares(lambda pose: pose.Log().tensor(), x0)
    assert isinstance(result.x, pp.LieTensor) and result.converged
    with pytest.raises(ValueError, match="LieTensor uses PyPose's retraction"):
        least_squares(lambda pose: pose.Log().tensor(), x0, x_scale=0.5)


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
