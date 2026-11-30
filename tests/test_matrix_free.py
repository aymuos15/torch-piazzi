"""Matrix-free models: ``H`` or ``J`` given as products (``from_operator``, ``from_jacobian`` with a tuple)."""

import importlib.util

import pytest
import torch

import piazzi
from piazzi._local_quadratic_model import LocalQuadraticModel

NEEDS_CG = pytest.mark.skipif(
    importlib.util.find_spec("torchsparsegradutils") is None, reason="needs torchsparsegradutils (piazzi[sparse])"
)
D = torch.float64
T = torch.linspace(0, 4, 40, dtype=D)
Y = 2.5 * torch.exp(-1.3 * T) + 0.01 * torch.sin(7 * T)


def residual_and_jacobian(x):
    e = torch.exp(-x[1] * T)
    r = x[0] * e - Y
    J = torch.stack([e, -x[0] * T * e], 1)
    return r, J


def dense_system(x):
    r, J = residual_and_jacobian(x)
    return LocalQuadraticModel.from_normal(0.5 * r @ r, J.T @ r, J.T @ J)


def operator_system(with_diag=True):
    def system(x):
        r, J = residual_and_jacobian(x)
        diag = (J * J).sum(0) if with_diag else None
        return LocalQuadraticModel.from_operator(0.5 * r @ r, J.T @ r, lambda v: J.T @ (J @ v), diag=diag)

    return system


def jacobian_system(with_diag=True):
    def system(x):
        r, J = residual_and_jacobian(x)
        diag = (lambda: (J * J).sum(0)) if with_diag else None
        return LocalQuadraticModel.from_jacobian(
            0.5 * r @ r, r, (lambda v: J @ v, lambda u: J.T @ u, tuple(J.shape)), diag=diag
        )

    return system


def random_problem(n=8, m=40, seed=0):
    gen = torch.Generator().manual_seed(seed)
    J = torch.randn(m, n, generator=gen, dtype=D)
    r = torch.randn(m, generator=gen, dtype=D)
    return J, r


def damping_of(kind, n):
    return torch.full((n,), 0.3, dtype=D) if kind == "uniform" else torch.linspace(0.05, 2.0, n, dtype=D)


# -- the model -----------------------------------------------------------------------------------------------------


def test_capabilities_and_the_absence_of_h():
    J, r = random_problem()
    op = LocalQuadraticModel.from_operator(r @ r / 2, J.T @ r, lambda v: J.T @ (J @ v))
    assert op.capabilities == {"matvec"}
    with pytest.raises(ValueError, match="matrix-free"):
        _ = op.H
    with pytest.raises(ValueError, match="no diagonal"):
        op.diag()
    with_diag = LocalQuadraticModel.from_operator(r @ r / 2, J.T @ r, lambda v: J.T @ (J @ v), diag=(J * J).sum(0))
    assert with_diag.capabilities == {"matvec", "diag"}
    jac = LocalQuadraticModel.from_jacobian(r @ r / 2, r, (lambda v: J @ v, lambda u: J.T @ u, tuple(J.shape)))
    assert jac.capabilities == {"matvec", "J"}
    dense = LocalQuadraticModel.from_jacobian(r @ r / 2, r, J)
    assert dense.capabilities == {"matvec", "H", "diag", "J", "J_dense"}
    assert LocalQuadraticModel.from_normal(r @ r / 2, J.T @ r, J.T @ J).capabilities == {"matvec", "H", "diag"}


def test_products_and_the_gradient_come_from_the_functions():
    J, r = random_problem()
    v = torch.randn(8, dtype=D)
    model = LocalQuadraticModel.from_jacobian(r @ r / 2, r, (lambda v: J @ v, lambda u: J.T @ u, tuple(J.shape)))
    torch.testing.assert_close(model.g, J.T @ r)
    torch.testing.assert_close(model.matvec(v), J.T @ (J @ v))


def test_a_callable_diagonal_is_called_once():
    J, r = random_problem()
    calls = []

    def diag():
        calls.append(1)
        return (J * J).sum(0)

    model = LocalQuadraticModel.from_operator(r @ r / 2, J.T @ r, lambda v: J.T @ (J @ v), diag=diag)
    torch.testing.assert_close(model.diag(), (J * J).sum(0))
    model.diag()
    assert len(calls) == 1


def test_rows_of_j_must_match_the_residuals():
    J, r = random_problem()
    with pytest.raises(ValueError, match="rows"):
        LocalQuadraticModel.from_jacobian(r @ r / 2, r[:-1], (lambda v: J @ v, lambda u: J.T @ u, tuple(J.shape)))


def test_a_non_finite_gradient_stops_the_run():
    def system(x):
        return LocalQuadraticModel.from_operator(
            torch.zeros((), dtype=D), torch.full_like(x, float("nan")), lambda v: v, diag=torch.ones_like(x)
        )

    res = piazzi.gauss_newton(system, torch.ones(3, dtype=D), method="lm")
    assert not res.converged
    assert "not finite" in res.message


# -- the linear solvers --------------------------------------------------------------------------------------------


@NEEDS_CG
@pytest.mark.parametrize("kind", ["uniform", "per-variable"])
@pytest.mark.parametrize("with_diag", [True, False])
def test_cg_on_an_operator_gives_the_dense_step(kind, with_diag):
    J, r = random_problem()
    damping = damping_of(kind, 8)
    diag = (J * J).sum(0) if with_diag else None
    model = LocalQuadraticModel.from_operator(r @ r / 2, J.T @ r, lambda v: J.T @ (J @ v), diag=diag)
    expected = piazzi.dense_solver(LocalQuadraticModel.from_normal(r @ r / 2, J.T @ r, J.T @ J), damping)
    step = model._solve(damping)  # the model's own choice: CG, with Jacobi only if it has the diagonal
    torch.testing.assert_close(step, expected, rtol=1e-4, atol=1e-6)
    precond = "jacobi" if with_diag else None
    tight = model._solve(damping, piazzi.cg_solver(tol=1e-12, max_iter=200, preconditioner=precond))
    torch.testing.assert_close(tight, expected, rtol=1e-9, atol=1e-11)


@NEEDS_CG
def test_cg_with_jacobi_needs_a_diagonal_and_says_so():
    J, r = random_problem()
    model = LocalQuadraticModel.from_operator(r @ r / 2, J.T @ r, lambda v: J.T @ (J @ v))
    with pytest.raises(ValueError, match="diag"):
        model._solve(damping_of("uniform", 8), piazzi.cg_solver(preconditioner="jacobi"))
    model._solve(damping_of("uniform", 8), piazzi.cg_solver(preconditioner=None))


@NEEDS_CG
def test_solvers_that_need_h_or_a_dense_j_refuse_a_matrix_free_model():
    J, r = random_problem()
    model = LocalQuadraticModel.from_jacobian(r @ r / 2, r, (lambda v: J @ v, lambda u: J.T @ u, tuple(J.shape)))
    damping = damping_of("uniform", 8)
    for solver, missing in (
        (piazzi.dense_solver, "H"),
        (piazzi.qr_solver(), "J_dense"),
        (piazzi.schur_solver(3, 1), "H"),
    ):
        with pytest.raises(ValueError, match=missing):
            model._solve(damping, solver)


@NEEDS_CG
@pytest.mark.parametrize("kind", ["uniform", "per-variable"])
def test_lsmr_on_a_jacobian_given_as_products_gives_the_dense_jacobian_step(kind):
    J, r = random_problem()
    damping = damping_of(kind, 8)
    product = LocalQuadraticModel.from_jacobian(r @ r / 2, r, (lambda v: J @ v, lambda u: J.T @ u, tuple(J.shape)))
    expected = LocalQuadraticModel.from_jacobian(r @ r / 2, r, J)._solve(damping, piazzi.lsmr_solver())
    torch.testing.assert_close(product._solve(damping, piazzi.lsmr_solver()), expected, rtol=1e-7, atol=1e-9)
    exact = piazzi.dense_solver(LocalQuadraticModel.from_normal(r @ r / 2, J.T @ r, J.T @ J), damping)
    torch.testing.assert_close(product._solve(damping, piazzi.lsmr_solver()), exact, rtol=1e-6, atol=1e-8)


# -- the nonlinear solvers -----------------------------------------------------------------------------------------

X0 = torch.tensor([1.0, 0.5], dtype=D)


@NEEDS_CG
@pytest.mark.parametrize("method", ["lm", "gn"])
@pytest.mark.parametrize("damping", ["identity", "marquardt"])
@pytest.mark.parametrize("build", [operator_system, jacobian_system], ids=["operator", "jacobian"])
def test_gauss_newton_and_lm_on_a_matrix_free_model_find_the_dense_minimum(method, damping, build):
    solver = piazzi.cg_solver(tol=1e-12, max_iter=100) if build is operator_system else piazzi.lsmr_solver()
    dense = piazzi.gauss_newton(dense_system, X0, method=method, damping=damping, linear_solver="dense", max_iter=100)
    free = piazzi.gauss_newton(build(), X0, method=method, damping=damping, linear_solver=solver, max_iter=100)
    assert dense.converged and free.converged, (dense.message, free.message)
    torch.testing.assert_close(free.x, dense.x, rtol=1e-6, atol=1e-8)
    assert free.n_system <= dense.n_system + 3  # inexact solves may cost an iteration or two, not more


@NEEDS_CG
@pytest.mark.parametrize("method", ["lm", "gn"])
@pytest.mark.parametrize("build", [operator_system, jacobian_system], ids=["operator", "jacobian"])
def test_identity_damping_without_a_diagonal_estimates_the_scale_and_converges(method, build):
    solver = piazzi.cg_solver(tol=1e-12, max_iter=100, preconditioner=None) if build is operator_system else None
    kwargs = {"linear_solver": solver} if solver is not None else {"linear_solver": piazzi.lsmr_solver()}
    dense = piazzi.gauss_newton(dense_system, X0, method=method, linear_solver="dense", max_iter=100)
    free = piazzi.gauss_newton(build(with_diag=False), X0, method=method, max_iter=100, **kwargs)
    assert free.converged, free.message
    torch.testing.assert_close(free.x, dense.x, rtol=1e-6, atol=1e-8)


@NEEDS_CG
def test_the_default_solver_of_an_operator_model_works_with_and_without_a_diagonal():
    for with_diag in (True, False):
        res = piazzi.levenberg_marquardt(operator_system(with_diag), X0, max_iter=100)
        assert res.converged, (with_diag, res.message)


def test_marquardt_damping_without_a_diagonal_is_refused_with_a_clear_message():
    with pytest.raises(ValueError, match="no diagonal"):
        piazzi.gauss_newton(operator_system(with_diag=False), X0, method="lm", damping="marquardt")


@pytest.mark.parametrize("method", ["dogleg", "trf"])
def test_dogleg_and_trf_refuse_a_matrix_free_model(method):
    with pytest.raises(ValueError, match="matrix-free"):
        piazzi.least_squares_system(operator_system(), X0, method=method)


@NEEDS_CG
def test_x_scale_rescales_the_products():
    scale = torch.tensor([2.0, 0.5], dtype=D)
    solver = piazzi.cg_solver(tol=1e-12, max_iter=100)
    dense = piazzi.least_squares_system(dense_system, X0, method="lm", x_scale=scale, linear_solver="dense")
    for build in (operator_system, jacobian_system):
        free = piazzi.least_squares_system(
            build(), X0, method="lm", x_scale=scale, linear_solver=solver if build is operator_system else "lsmr"
        )
        assert free.converged, free.message
        torch.testing.assert_close(free.x, dense.x, rtol=1e-6, atol=1e-8)


@NEEDS_CG
def test_a_float32_objective_with_the_default_float64_solve_calls_the_products_in_float32():
    seen = set()

    def system(x):
        r, J = residual_and_jacobian(x.to(D))
        r, J = r.float(), J.float()

        def matvec(v):
            seen.add(v.dtype)
            return J.T @ (J @ v)

        return LocalQuadraticModel.from_operator(0.5 * r @ r, J.T @ r, matvec, diag=(J * J).sum(0))

    res = piazzi.levenberg_marquardt(system, X0.float(), max_iter=100, xtol=1e-5, ftol=1e-7)
    assert res.x.dtype == torch.float32
    assert seen == {torch.float32}  # the solve ran in float64, the user's products never saw it
    torch.testing.assert_close(res.x.double(), torch.tensor([2.5, 1.3], dtype=D), rtol=0.05, atol=0.05)


@NEEDS_CG
def test_a_callable_diagonal_is_called_once_per_model_during_a_run():
    calls = []

    def system(x):
        r, J = residual_and_jacobian(x)
        count = [0]
        calls.append(count)

        def diag():
            count[0] += 1
            return (J * J).sum(0)

        return LocalQuadraticModel.from_operator(0.5 * r @ r, J.T @ r, lambda v: J.T @ (J @ v), diag=diag)

    res = piazzi.gauss_newton(system, X0, method="lm", damping="marquardt", max_iter=50)
    assert res.converged
    assert max(c[0] for c in calls) == 1


def test_a_diagonal_of_the_wrong_size_is_refused():
    J, r = random_problem()
    products = (lambda v: J @ v, lambda u: J.T @ u, tuple(J.shape))
    with pytest.raises(ValueError, match="diag has 7 entries"):
        LocalQuadraticModel.from_operator(r @ r / 2, J.T @ r, lambda v: J.T @ (J @ v), diag=torch.ones(7, dtype=D))
    with pytest.raises(ValueError, match="diag has 7 entries"):
        LocalQuadraticModel.from_jacobian(r @ r / 2, r, products, diag=torch.ones(7, dtype=D))
    late = LocalQuadraticModel.from_operator(
        r @ r / 2, J.T @ r, lambda v: J.T @ (J @ v), diag=lambda: torch.ones(7, dtype=D)
    )
    with pytest.raises(ValueError, match="diag has 7 entries"):
        late.diag()
    with pytest.raises(ValueError, match="columns"):
        LocalQuadraticModel.from_jacobian(r @ r / 2, r, (products[0], products[1], (40, 9)))


def test_a_diagonal_given_as_a_tensor_is_detached():
    J, r = random_problem()
    diag = ((J * J).sum(0)).requires_grad_()
    model = LocalQuadraticModel.from_operator(r @ r / 2, J.T @ r, lambda v: J.T @ (J @ v), diag=diag * 2)
    assert not model.diag().requires_grad


def test_the_mean_diagonal_estimate_is_on_the_scale_of_the_mean_not_the_largest_eigenvalue():
    gen = torch.Generator().manual_seed(1)
    J = torch.randn(400, 200, generator=gen, dtype=D)
    r = torch.randn(400, generator=gen, dtype=D)
    model = LocalQuadraticModel.from_operator(r @ r / 2, J.T @ r, lambda v: J.T @ (J @ v))
    mean = float((J * J).sum(0).mean())
    assert 0.8 * mean < model._mean_diag_estimate(probes=40) < 1.2 * mean
    assert model._norm_estimate() > 1.5 * mean  # the largest eigenvalue is much larger than the mean diagonal here
