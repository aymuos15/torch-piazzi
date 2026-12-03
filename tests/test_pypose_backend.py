import importlib
import subprocess
import sys

import pytest
import torch
from problems import fun_rosenbrock

import piazzi

try:
    import piazzi.pypose as pzp  # first: it silences PyPose's import-time warnings, which tests treat as errors
except ImportError:  # PyPose is optional
    pzp = pp = None
else:
    import pypose as pp

needs_pypose = pytest.mark.skipif(pzp is None, reason="PyPose is not installed")

THETA = torch.tensor([2.5, 1.3], dtype=torch.float64)


def exp_fit(dtype=torch.float64):
    t = torch.linspace(0, 4, 40, dtype=dtype)
    y = (THETA.to(dtype)[0] * torch.exp(-THETA.to(dtype)[1] * t)) + 0.01 * torch.sin(7 * t)
    return (lambda th: th[0] * torch.exp(-th[1] * t) - y), torch.tensor([2.0, 1.0], dtype=dtype)


def test_import_piazzi_does_not_load_pypose():
    code = "import sys, piazzi; assert 'pypose' not in sys.modules and 'piazzi.pypose' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_import_error_without_pypose(monkeypatch):
    monkeypatch.setitem(sys.modules, "pypose", None)
    for name in ("piazzi.pypose", "piazzi.pypose._least_squares"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    with pytest.raises(ImportError, match=r"piazzi\[pypose\]"):
        importlib.import_module("piazzi.pypose")


@needs_pypose
@pytest.mark.parametrize("method", ["gn", "lm"])
@pytest.mark.parametrize(("dtype", "tol"), [(torch.float64, 1e-8), (torch.float32, 1e-3)])
def test_matches_native_solver(method, dtype, tol):
    fun, x0 = exp_fit(dtype)
    ref = piazzi.least_squares(fun, x0, method=method)
    res = pzp.least_squares(fun, x0, method=method)
    assert res.converged, res.message
    assert res.x.dtype == dtype and res.x.shape == x0.shape
    assert torch.allclose(res.x, ref.x, atol=tol, rtol=tol)
    assert abs(float(res.fun) - float(ref.fun)) <= tol * max(1.0, float(ref.fun))
    assert res.n_fun_grad == 0


@needs_pypose
@pytest.mark.parametrize("method", ["gn", "lm"])
def test_counts_are_exact_and_nothing_is_evaluated_twice(method):
    fun, x0 = exp_fit()
    plain, grad = [], []

    def counted(x):
        (grad if torch.is_grad_enabled() else plain).append(x.detach().clone())
        return fun(x)

    res = pzp.least_squares(counted, x0, method=method)
    assert res.n_fun == len(plain) and res.n_system == len(grad)
    # Plain evaluations are never repeated at a point (only the Jacobian's evaluation repeats
    # the residuals at its own point, as PyPose's does).
    for i in range(len(plain)):
        for j in range(i):
            assert not torch.equal(plain[i], plain[j])
    # x0, then one trial per iteration (a rejected Levenberg-Marquardt trial costs one more).
    assert res.n_system == res.n_iter
    if method == "gn":
        assert res.n_fun == res.n_iter + 1


@needs_pypose
def test_no_aliasing():
    fun, x0 = exp_fit()
    x0_before = x0.clone()
    seen = []

    def keep(x):
        seen.append(x)
        return fun(x)

    res = pzp.least_squares(keep, x0)
    assert torch.equal(x0, x0_before)
    res.x.add_(1.0)
    assert torch.equal(x0, x0_before)
    assert all(s is not res.x for s in seen)


@needs_pypose
@pytest.mark.parametrize("solver", ["pinv", "lstsq", "cholesky", "cg"])
@pytest.mark.parametrize("strategy", ["constant", "adaptive", "trust_region"])
def test_solver_and_strategy_options(solver, strategy):
    fun, x0 = exp_fit()
    options = {"cg": {"tol": 1e-12}}.get(solver)
    res = pzp.least_squares(
        fun,
        x0,
        solver=solver,
        strategy=strategy,
        solver_options=options,
        strategy_options={"damping": 1e-4} if strategy != "trust_region" else {"radius": 1e4},
    )
    assert res.converged, res.message
    assert torch.allclose(res.x, THETA, atol=1e-2)
    assert isinstance(res.raw, pp.optim.LevenbergMarquardt)


@needs_pypose
def test_accepts_pypose_objects():
    fun, x0 = exp_fit()
    res = pzp.least_squares(
        fun, x0, solver=pp.optim.solver.Cholesky(), strategy=pp.optim.strategy.Adaptive(damping=1e-3), reject=4
    )
    assert res.converged and res.raw.reject == 4


@needs_pypose
def test_gauss_newton_uphill_step_is_not_taken():
    # PyPose's Gauss-Newton has no line search: the first full step from here raises the cost.
    x0 = torch.tensor([-1.2, 1.0], dtype=torch.float64)
    res = pzp.least_squares(fun_rosenbrock, x0, method="gn")
    assert not res.converged and "did not decrease" in res.message
    assert torch.equal(res.x, x0)
    assert float(res.fun) == pytest.approx(0.5 * float(fun_rosenbrock(x0).square().sum()))


@needs_pypose
def test_levenberg_marquardt_never_returns_a_worse_point():
    x0 = torch.tensor([-1.2, 1.0], dtype=torch.float64)
    f0 = 0.5 * float(fun_rosenbrock(x0).square().sum())
    res = pzp.least_squares(fun_rosenbrock, x0, strategy="constant", strategy_options={"damping": 1e-3}, solver="lstsq")
    assert float(res.fun) <= f0
    assert float(res.fun) == pytest.approx(0.5 * float(fun_rosenbrock(res.x).square().sum()))
    res = pzp.least_squares(fun_rosenbrock, x0, strategy="adaptive")
    assert res.converged, res.message
    assert torch.allclose(res.x, torch.ones(2, dtype=torch.float64), atol=1e-6)


@needs_pypose
def test_non_finite_cost_is_not_accepted():
    x0 = torch.tensor([1.0, 1.0], dtype=torch.float64)

    def fun(x):
        r = torch.stack([x[0] - 3, x[1] - 2])
        return r * torch.where(x[0] > 1.5, torch.nan, 1.0)

    res = pzp.least_squares(fun, x0, method="gn")
    assert not res.converged and torch.equal(res.x, x0) and torch.isfinite(res.fun)


@needs_pypose
def test_callback_info_and_stop():
    fun, x0 = exp_fit()
    infos = []
    res = pzp.least_squares(fun, x0, callback=lambda info: infos.append(info) and False)
    assert [i.iteration for i in infos] == list(range(res.n_iter))
    assert infos[-1].n_fun == res.n_fun and infos[-1].n_system == res.n_system
    assert torch.equal(infos[-1].x, res.x) and torch.allclose(infos[-1].fun, res.fun)
    assert all(i.accepted for i in infos) and infos[0].fun_start > infos[0].fun
    stopped = pzp.least_squares(fun, x0, callback=lambda info: True)
    assert stopped.n_iter == 1 and not stopped.converged and "callback" in stopped.message


@needs_pypose
def test_has_aux():
    fun, x0 = exp_fit()
    res = pzp.least_squares(lambda x: (fun(x), {"norm": x.norm()}), x0, has_aux=True)
    assert res.aux["norm"].requires_grad is False
    assert torch.allclose(res.aux["norm"], res.x.norm())


@needs_pypose
def test_lie_tensor_x0():
    gen = torch.Generator().manual_seed(0)
    target = pp.Exp(pp.se3(0.3 * torch.randn(6, generator=gen, dtype=torch.float64)))
    x0 = pp.identity_SE3(dtype=torch.float64)
    res = pzp.least_squares(lambda X: (X.Inv() @ target).Log(), x0)
    assert res.converged, res.message
    assert isinstance(res.x, pp.LieTensor) and res.x.ltype == x0.ltype
    assert torch.allclose(res.x.tensor(), target.tensor(), atol=1e-8)
    assert torch.equal(x0.tensor(), pp.identity_SE3(dtype=torch.float64).tensor())
    assert res.n_system == res.n_iter


@needs_pypose
def test_argument_errors():
    fun, x0 = exp_fit()
    with pytest.raises(ValueError, match="method"):
        pzp.least_squares(fun, x0, method="dogleg")
    with pytest.raises(ValueError, match="lm"):
        pzp.least_squares(fun, x0, method="gn", strategy="constant")
    with pytest.raises(ValueError, match="solver"):
        pzp.least_squares(fun, x0, solver="svd")
    with pytest.raises(ValueError, match="by name"):
        pzp.least_squares(fun, x0, solver=pp.optim.solver.PINV(), solver_options={"rcond": 1e-3})
    with pytest.raises(TypeError):
        pzp.least_squares(fun, torch.tensor([1, 2]))
    with pytest.raises(ValueError, match="already uses PyPose's retraction"):
        pzp.least_squares(fun, pp.identity_SE3(dtype=x0.dtype), manifold=piazzi.SE3(side="left", retraction="exp"))
    with pytest.raises(ValueError, match="already uses PyPose's retraction"):
        pzp.least_squares(fun, pp.identity_SE3(dtype=x0.dtype), x_scale=0.5)


@needs_pypose
@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_stays_on_the_device_of_x0(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS is not available")
    t = torch.linspace(0, 4, 40, device=device)
    y = 2.5 * torch.exp(-1.3 * t)
    x0 = torch.tensor([1.0, 0.5], device=device)
    res = pzp.least_squares(lambda p: p[0] * torch.exp(-p[1] * t) - y, x0)
    assert res.converged and res.x.device == x0.device and res.fun.device == x0.device
    assert torch.allclose(res.x.cpu(), torch.tensor([2.5, 1.3]), atol=1e-4)


@needs_pypose
def test_user_prints_are_not_swallowed(capsys):
    fun, x0 = exp_fit()
    pzp.least_squares(lambda x: (print("evaluated"), fun(x))[1], x0, max_iter=1)
    assert "evaluated" in capsys.readouterr().out


@needs_pypose
def test_solver_failure_is_reported():
    def failing(A, b):
        raise RuntimeError("singular")

    fun, x0 = exp_fit()
    res = pzp.least_squares(fun, x0, solver=failing)
    assert not res.converged and "linear solver failed" in res.message and torch.equal(res.x, x0)


@needs_pypose
def test_convergence_is_relative_to_the_scale_of_x():
    t = torch.linspace(1, 2, 20, dtype=torch.float64)
    scale = 1e-8
    res = pzp.least_squares(lambda x: x[0] * t - 2.0 * scale * t, torch.tensor([0.5 * scale], dtype=torch.float64))
    assert torch.allclose(res.x, torch.tensor([2.0 * scale], dtype=torch.float64), rtol=1e-6)


@needs_pypose
def test_broken_graph_reports_zero_gradient():
    fun, x0 = exp_fit()

    def detached(x):
        return fun(x.detach()) + x.detach().sum() * 0

    res = pzp.least_squares(detached, x0, method="gn")
    assert not res.converged and "exactly zero" in res.message and torch.equal(res.x, x0)


@needs_pypose
def test_solver_failure_message_has_the_cause():
    def failing(A, b):
        raise RuntimeError("singular matrix")

    fun, x0 = exp_fit()
    res = pzp.least_squares(fun, x0, solver=failing)
    assert "singular matrix" in res.message


@needs_pypose
def test_rejected_step_on_a_lie_tensor_restores_the_point():
    # A penalty that switches on away from the origin makes Gauss-Newton's full step go uphill, whatever the
    # PyPose version: the wrapper must undo it.
    target = pp.Exp(pp.se3(torch.tensor([0.5, 0.2, -0.3, 0.1, 0.0, 0.0], dtype=torch.float64)))
    x0 = pp.identity_SE3(dtype=torch.float64)

    def fun(X):
        r = (X.Inv() @ target).Log().tensor()
        return r + 1e3 * (X.translation().norm() > 0.1).to(r.dtype)

    last = []
    res = pzp.least_squares(fun, x0, method="gn", callback=last.append)
    assert not last[-1].accepted and not res.converged
    assert isinstance(res.x, pp.LieTensor) and res.x.ltype == x0.ltype
    assert torch.equal(res.x.tensor(), x0.tensor()) and torch.equal(last[-1].x.tensor(), x0.tensor())


@needs_pypose
def test_zero_x0_uses_a_reachable_step_tolerance():
    t = torch.linspace(1, 2, 20)
    res = pzp.least_squares(lambda x: x[0] * t - 3.0 * t, torch.zeros(1), method="gn")
    assert res.converged, res.message
    assert torch.allclose(res.x, torch.tensor([3.0]), atol=1e-4)


def registration(dtype):
    """Points ``P`` moved by a pose ``T``, and the residuals of a 4 x 4 pose ``X`` against them."""
    gen = torch.Generator().manual_seed(0)
    P = torch.randn(30, 3, dtype=dtype, generator=gen)
    T = piazzi.se3_exp(torch.tensor([0.5, -0.2, 0.1, 0.4, 0.2, -0.3], dtype=dtype))
    Q = P @ T[:3, :3].T + T[:3, 3]
    return P, T, Q


@needs_pypose
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_se3_runs_as_a_pypose_lie_tensor(dtype):
    # manifold=piazzi.SE3(side="left", retraction="exp") is PyPose's own update: the run must match one started
    # from a pypose.SE3 LieTensor, while fun, the callback and the result see 4 x 4 matrices.
    P, T, Q = registration(dtype)
    seen, points = [], []

    def fun(X):
        points.append(type(X))
        return P @ X[:3, :3].T + X[:3, 3] - Q

    x0 = torch.eye(4, dtype=dtype)
    res = pzp.least_squares(fun, x0, manifold=piazzi.SE3(side="left", retraction="exp"), callback=seen.append)
    ref = pzp.least_squares(lambda X: fun(X.matrix()), pp.identity_SE3(dtype=dtype))
    assert res.converged, res.message
    assert set(points) == {torch.Tensor}
    assert type(res.x) is torch.Tensor and res.x.shape == (4, 4) and res.x.dtype == dtype
    assert all(type(info.x) is torch.Tensor and info.x.shape == (4, 4) for info in seen)
    torch.testing.assert_close(res.x, ref.x.matrix())
    assert (res.n_iter, res.n_fun, res.n_system) == (ref.n_iter, ref.n_fun, ref.n_system)
    atol = 1e-5 if dtype == torch.float32 else 1e-12
    torch.testing.assert_close(res.x, T, atol=atol, rtol=0)
    assert torch.equal(x0, torch.eye(4, dtype=dtype))


@needs_pypose
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_so3_runs_as_a_pypose_lie_tensor(dtype):
    P, T, _ = registration(dtype)
    R = T[:3, :3]
    res = pzp.least_squares(lambda X: P @ X.T - P @ R.T, torch.eye(3, dtype=dtype), manifold=piazzi.SO3(side="left"))
    ref = pzp.least_squares(lambda X: P @ X.matrix().T - P @ R.T, pp.identity_SO3(dtype=dtype))
    assert res.converged, res.message
    torch.testing.assert_close(res.x, ref.x.matrix())
    torch.testing.assert_close(res.x, R, atol=1e-5 if dtype == torch.float32 else 1e-12, rtol=0)


@needs_pypose
def test_euclidean_manifold_is_plain_addition():
    fun, x0 = exp_fit()
    res = pzp.least_squares(fun, x0, manifold=piazzi.Euclidean())
    ref = pzp.least_squares(fun, x0)
    assert torch.equal(res.x, ref.x) and (res.n_fun, res.n_system) == (ref.n_fun, ref.n_system)


@needs_pypose
@pytest.mark.parametrize(
    ("manifold", "x0", "match"),
    [
        (lambda: piazzi.SE3(), torch.eye(4), "side='right', retraction='decoupled'"),
        (lambda: piazzi.SE3(side="left"), torch.eye(4), "retraction='decoupled'"),
        (lambda: piazzi.SE3(side="right", retraction="exp"), torch.eye(4), "side='right'"),
        (lambda: piazzi.SO3(), torch.eye(3), "side='left'"),
        (lambda: piazzi.Subset(3, [0]), torch.ones(3), "got Subset"),
        (lambda: piazzi.Product(piazzi.SO3(side="left"), piazzi.Euclidean(1)), torch.ones(10), "got Product"),
        (lambda: piazzi.SE3(side="left", retraction="exp"), torch.eye(3), "16 entries"),
    ],
)
def test_manifolds_pypose_cannot_update_are_rejected(manifold, x0, match):
    # The wrapper uses PyPose's own updates and emulates nothing: a manifold whose plus is not PyPose's raises.
    with pytest.raises(ValueError, match=match):
        pzp.least_squares(lambda x: x.reshape(-1), x0, manifold=manifold())


@needs_pypose
def test_x_scale_does_not_combine_with_a_lie_group():
    with pytest.raises(ValueError, match="no scaling of its Lie group updates"):
        pzp.least_squares(lambda x: x.reshape(-1), torch.eye(3), manifold=piazzi.SO3(side="left"), x_scale=2.0)


@needs_pypose
def test_x_scale_far_from_the_origin_keeps_the_relative_step_test():
    # Regression: x_scale used to run PyPose on the offset from x0, which starts at 0, so the step test relative to
    # max|x| became nearly absolute. Far from the origin, x_scale=1 then took an extra iteration and ended
    # unconverged ("the gradient J^T r is exactly zero") where the unscaled run converged.
    t = torch.tensor([10000.003, -20000.001], dtype=torch.float64)

    def fun(x):
        return torch.stack([x[0] - t[0] + 0.1 * (x[1] - t[1]) ** 2, 3 * (x[1] - t[1]), torch.ones((), dtype=t.dtype)])

    x0 = torch.tensor([10000.0, -20000.0], dtype=torch.float64)
    ref = pzp.least_squares(fun, x0)
    assert ref.converged, ref.message
    for x_scale in (1.0, torch.tensor([1.0, 100.0])):
        res = pzp.least_squares(fun, x0, x_scale=x_scale)
        assert res.converged, res.message
        assert (res.n_iter, res.n_fun, res.n_system) == (ref.n_iter, ref.n_fun, ref.n_system)
        torch.testing.assert_close(res.x, ref.x)


@needs_pypose
def test_x_scale_evaluates_x0_exactly_and_changes_the_damping():
    fun, x0 = exp_fit()
    seen = []

    def recording(x):
        seen.append(x.detach().clone())
        return fun(x)

    res = pzp.least_squares(recording, x0, x_scale=torch.tensor([10.0, 0.1]))
    ref = pzp.least_squares(fun, x0)
    assert torch.equal(seen[0], x0)
    assert res.converged and ref.converged
    torch.testing.assert_close(res.x, ref.x, atol=1e-6, rtol=0)
    with pytest.raises(ValueError, match="3 entries"):
        pzp.least_squares(fun, x0, x_scale=[1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="positive"):
        pzp.least_squares(fun, x0, x_scale=-1.0)


@needs_pypose
@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_se3_stays_on_the_device_of_x0(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS is not available")
    P, T, Q = (a.to(device) for a in registration(torch.float32))
    res = pzp.least_squares(
        lambda X: P @ X[:3, :3].T + X[:3, 3] - Q,
        torch.eye(4, device=device),
        manifold=piazzi.SE3(side="left", retraction="exp"),
    )
    assert res.converged, res.message
    assert res.x.device == P.device and res.fun.device == P.device
    torch.testing.assert_close(res.x.cpu(), T.cpu(), atol=1e-5, rtol=0)


@needs_pypose
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_se3_pivot_runs_as_a_shifted_pypose_lie_tensor(dtype):
    # With a pivot c, PyPose optimises Y = C^-1 X: each step must be the pivoted update C Exp(delta) C^-1 X, and the
    # run must match one started from a pypose.SE3 LieTensor whose cost composes with C itself.
    P, T, Q = registration(dtype)
    P, Q = P + 10, Q + T[:3, :3] @ P.new_full((3,), 10.0)  # an object away from the origin
    c = P.mean(0)
    manifold = piazzi.SE3(side="left", retraction="exp", pivot=c)
    C = torch.eye(4, dtype=dtype)
    C[:3, 3] = c
    points = []

    def fun(X):
        points.append(X.detach().clone())
        return P @ X[:3, :3].T + X[:3, 3] - Q

    x0 = torch.eye(4, dtype=dtype)
    seen = []
    res = pzp.least_squares(fun, x0, manifold=manifold, callback=seen.append)
    ref = pzp.least_squares(lambda Y: fun(C @ Y.matrix()), pp.from_matrix(torch.linalg.inv(C), ltype=pp.SE3_type))
    assert res.converged, res.message
    torch.testing.assert_close(res.x, C @ ref.x.matrix())
    assert (res.n_iter, res.n_fun, res.n_system) == (ref.n_iter, ref.n_fun, ref.n_system)
    torch.testing.assert_close(points[0], x0, atol=100 * torch.finfo(dtype).eps, rtol=0)
    # Every accepted step moves the pose by the pivoted update of a tangent vector: minus recovers it, and plus
    # rebuilds the point the callback saw.
    previous = x0
    for info in seen:
        if info.accepted:
            delta = manifold.minus(info.x, previous)
            torch.testing.assert_close(
                manifold.plus(previous, delta), info.x, atol=1e-4 if dtype == torch.float32 else 1e-10, rtol=0
            )
            previous = info.x
    torch.testing.assert_close(res.x, T, atol=1e-3 if dtype == torch.float32 else 1e-10, rtol=0)


@needs_pypose
def test_pypose_manifolds_are_piazzis_with_pypose_updates():
    se3, so3 = pzp.SE3(pivot=[1.0, 2.0, 3.0]), pzp.SO3()
    assert isinstance(se3, piazzi.SE3) and (se3.side, se3.retraction) == ("left", "exp")
    assert se3.pivot is not None and se3.pivot.tolist() == [1.0, 2.0, 3.0]
    assert isinstance(so3, piazzi.SO3) and so3.side == "left"
    P, _, Q = registration(torch.float64)
    res = pzp.least_squares(lambda X: P @ X[:3, :3].T + X[:3, 3] - Q, torch.eye(4, dtype=torch.float64), manifold=se3)
    assert res.converged, res.message
    with pytest.raises(ValueError, match=r"piazzi\.pypose\.SE3"):
        pzp.least_squares(lambda X: X.reshape(-1), torch.eye(4), manifold=piazzi.SE3())
