"""Tests of :meth:`piazzi.LocalQuadraticModel.from_jacobian` and :func:`piazzi.qr_solver`."""

import pytest
import torch

import piazzi
from piazzi._local_quadratic_model import LocalQuadraticModel

# What every model with a stored H gives a linear solver.
BASIC = frozenset({"H", "matvec", "diag"})

CSR_BETA = pytest.mark.filterwarnings("ignore:Sparse (CSR|CSC|BSR|BSC) tensor support is in beta:UserWarning")


def random_problem(m, n, seed=0):
    gen = torch.Generator().manual_seed(seed)
    J = torch.randn(m, n, generator=gen, dtype=torch.float64)
    r = torch.randn(m, generator=gen, dtype=torch.float64)
    return J, r


def jacobian_model(J, r):
    return LocalQuadraticModel.from_jacobian(0.5 * torch.dot(r, r), r, J)


def test_from_jacobian_gives_the_gradient_and_forms_h_only_when_asked():
    J, r = random_problem(30, 4)
    model = jacobian_model(J, r)
    assert model.capabilities == BASIC | {"J", "J_dense"}
    assert torch.allclose(model.g, J.T @ r)
    # diag, matvec and the finiteness check do not form H = J^T J ...
    v = torch.arange(4, dtype=torch.float64)
    assert torch.allclose(model.diag(), (J.T @ J).diagonal())
    assert torch.allclose(model.matvec(v), J.T @ J @ v)
    assert model._is_finite()
    assert model._H is None
    # ... reading H does, once.
    H = model.H
    assert torch.allclose(H, J.T @ J) and model.H is H
    assert torch.allclose(model.diag(), H.diagonal())


def test_the_diagonal_of_a_jacobian_model_is_computed_once():
    """It is a pass over J (read several times per iteration), so the model keeps it, and H is not formed for it."""
    J, r = random_problem(30, 4)
    model = jacobian_model(J, r)
    first = model.diag()
    assert model.diag() is first and model._H is None
    assert torch.allclose(first, (J * J).sum(dim=0))


@CSR_BETA
def test_from_jacobian_rejects_a_block_layout():
    J, r = random_problem(6, 3)
    with pytest.raises(ValueError, match="dense, COO, CSR or CSC"):
        LocalQuadraticModel.from_jacobian(torch.tensor(0.0), r, J.to_sparse_bsr((1, 1)))


def test_as_normal_forms_h_and_lets_go_of_the_jacobian():
    J, r = random_problem(30, 4)
    normal = jacobian_model(J, r)._as_normal()
    assert normal.J is None and normal.r is None and normal.capabilities == BASIC
    assert torch.allclose(normal.H, J.T @ J)
    assert normal._as_normal() is normal


def test_to_moves_the_jacobian_and_keeps_h_unformed():
    J, r = random_problem(10, 3)
    moved = jacobian_model(J, r)._to("cpu", torch.float32)
    assert moved.J is not None and moved.r is not None
    assert moved.J.dtype == moved.r.dtype == moved.g.dtype == torch.float32
    assert moved._H is None


def test_a_model_returned_by_a_system_keeps_its_jacobian_and_unformed_h():
    J, r = random_problem(10, 3)
    kept = LocalQuadraticModel._from_system_output(jacobian_model(J, r), has_aux=False)
    assert kept.J is not None and kept.J.data_ptr() == J.data_ptr()
    assert kept._H is None


@pytest.mark.parametrize("shape", [(30, 4), (4, 4), (3, 6)])  # tall, square, and wide (underdetermined)
@pytest.mark.parametrize("damping_value", [1e-3, 0.5, 40.0])
def test_qr_solver_matches_the_normal_equations(shape, damping_value):
    J, r = random_problem(*shape)
    model = jacobian_model(J, r)
    damping = torch.linspace(0.5, 1.5, shape[1], dtype=torch.float64) * damping_value
    expected = torch.linalg.solve(J.T @ J + torch.diag(damping), -J.T @ r)
    d = model._solve(damping, piazzi.qr_solver())
    torch.testing.assert_close(d, expected, rtol=1e-9, atol=1e-12)
    assert model._H is None  # the QR path never formed J^T J


def test_the_factorisation_is_computed_once_per_model():
    J, r = random_problem(50, 5)
    model = jacobian_model(J, r)
    solver = piazzi.qr_solver()
    model._solve(torch.full((5,), 0.1, dtype=torch.float64), solver)
    factor = model._cache["qr"]
    for lam in (1.0, 10.0):  # rejected trials raise the damping: no new pass over J
        model._solve(torch.full((5,), lam, dtype=torch.float64), solver)
        assert model._cache["qr"] is factor


@pytest.mark.parametrize("layout", ["coo", "csr", "csc"])
def test_qr_needs_a_dense_jacobian(layout):
    J, r = random_problem(8, 3)
    sparse = {"coo": J.to_sparse_coo, "csr": J.to_sparse_csr, "csc": J.to_sparse_csc}[layout]()
    model = jacobian_model(sparse, r)
    assert model.capabilities == BASIC | {"J"}
    with pytest.raises(ValueError, match=r"needs.*J_dense"):
        model._solve(torch.zeros(3, dtype=torch.float64), piazzi.qr_solver())


def test_qr_needs_the_jacobian():
    model = LocalQuadraticModel.from_normal(torch.tensor(0.0), torch.ones(2), torch.eye(2))
    with pytest.raises(ValueError, match=r"needs.*J"):
        model._solve(torch.zeros(2), piazzi.qr_solver())


def exp_problem():
    t = torch.linspace(0, 4, 30, dtype=torch.float64)
    y = 2.5 * torch.exp(-1.3 * t) + 0.01 * torch.sin(7 * t)
    return (lambda th: th[0] * torch.exp(-th[1] * t) - y), torch.tensor([1.0, 0.5], dtype=torch.float64)


@pytest.mark.parametrize("method", ["lm", "gn"])
@pytest.mark.parametrize("loss", ["linear", "huber", "cauchy"])
def test_least_squares_with_qr_reaches_the_same_minimum(method, loss):
    fun, x0 = exp_problem()
    options = {"loss": loss, "f_scale": 0.05, "method": method}
    dense = piazzi.least_squares(fun, x0, **options)
    qr = piazzi.least_squares(fun, x0, linear_solver="qr", **options)
    assert dense.converged and qr.converged, (dense.message, qr.message)
    torch.testing.assert_close(qr.x, dense.x, rtol=1e-6, atol=1e-8)
    assert qr.n_system <= dense.n_system + 3  # the same method, so about the same number of evaluations


def test_qr_with_a_scipy_curvature():
    fun, x0 = exp_problem()
    options = {"loss": "soft_l1", "f_scale": 0.05, "curvature": "scipy", "method": "gn"}
    dense = piazzi.least_squares(fun, x0, **options)
    qr = piazzi.least_squares(fun, x0, linear_solver="qr", **options)
    torch.testing.assert_close(qr.x, dense.x, rtol=1e-6, atol=1e-8)


def test_qr_on_an_se3_registration():
    gen = torch.Generator().manual_seed(3)
    pts = torch.randn(40, 3, generator=gen, dtype=torch.float64)
    true = piazzi.SE3().plus(
        torch.eye(4, dtype=torch.float64), torch.tensor([0.1, -0.2, 0.05, 0.02, 0.03, -0.01], dtype=torch.float64)
    )
    target = pts @ true[:3, :3].T + true[:3, 3]

    def residuals(T):
        return (pts @ T[:3, :3].T + T[:3, 3] - target).reshape(-1)

    kwargs = {"manifold": piazzi.SE3(), "method": "lm"}
    dense = piazzi.least_squares(residuals, torch.eye(4, dtype=torch.float64), **kwargs)
    qr = piazzi.least_squares(residuals, torch.eye(4, dtype=torch.float64), linear_solver="qr", **kwargs)
    assert dense.converged and qr.converged
    torch.testing.assert_close(qr.x, dense.x, rtol=1e-7, atol=1e-9)


def test_qr_is_better_conditioned_than_the_normal_equations():
    """Vandermonde of degree 11: cond(J) ~ 1e8, so the normal equations have cond ~ 1e16."""
    t = torch.linspace(0, 1, 40, dtype=torch.float64)
    V = torch.stack([t**k for k in range(12)], dim=1)
    y = V @ torch.ones(12, dtype=torch.float64)
    exact = torch.linalg.lstsq(V, y[:, None], driver="gelsd").solution[:, 0]

    def fun(c):
        return V @ c - y

    x0 = torch.zeros(12, dtype=torch.float64)
    kwargs = {"method": "gn", "gn_ridge": 1e-14, "step_tol": 1e-14, "max_iter": 100}
    dense = piazzi.least_squares(fun, x0, **kwargs)
    qr = piazzi.least_squares(fun, x0, linear_solver="qr", **kwargs)
    err_dense, err_qr = (dense.x - exact).norm().item(), (qr.x - exact).norm().item()
    assert err_qr < 1e-7
    assert err_dense > 20 * err_qr
    assert qr.n_iter < dense.n_iter


def test_qr_on_a_tuple_system_raises_before_any_step():
    def system(x):
        return 0.5 * (x**2).sum(), x, torch.eye(2, dtype=torch.float64)

    with pytest.raises(ValueError, match=r"needs.*J"):
        piazzi.gauss_newton(system, torch.ones(2, dtype=torch.float64), linear_solver="qr")


@pytest.mark.parametrize("solver", [piazzi.dogleg, piazzi.trf])
def test_dogleg_and_trf_say_that_they_cannot_use_qr(solver):
    fun, x0 = exp_problem()
    system = piazzi.residual_model(fun)
    with pytest.raises(ValueError, match=r"needs.*J"):
        solver(system, x0, linear_solver="qr", **({"tr_solver": "subspace"} if solver is piazzi.trf else {}))


def test_the_linear_solver_names():
    fun, x0 = exp_problem()
    for name in ("dense", "qr"):
        assert piazzi.least_squares(fun, x0, linear_solver=name).converged
    with pytest.raises(ValueError, match="linear_solver must be"):
        piazzi.least_squares(fun, x0, linear_solver="lu")
