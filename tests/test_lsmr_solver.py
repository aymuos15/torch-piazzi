"""Tests of :func:`piazzi.lsmr_solver` and of a sparse Jacobian in :meth:`piazzi.LocalQuadraticModel.from_jacobian`."""

import importlib.util
import sys

import pytest
import torch

import piazzi
from piazzi._local_quadratic_model import LocalQuadraticModel
from piazzi._sparse import column_sq_norms, diagonal, entries

# What every model with a stored H gives a linear solver.
BASIC = frozenset({"H", "matvec", "diag"})

CSR_BETA = pytest.mark.filterwarnings("ignore:Sparse (CSR|CSC|BSR|BSC) tensor support is in beta:UserWarning")
NEEDS_LSMR = pytest.mark.skipif(
    importlib.util.find_spec("torchsparsegradutils") is None, reason='lsmr_solver needs the "sparse" extra'
)
LAYOUTS = ["dense", "coo", "csr", "csc"]


def random_problem(m, n, density=0.3, seed=0):
    gen = torch.Generator().manual_seed(seed)
    J = torch.randn(m, n, generator=gen, dtype=torch.float64) * (torch.rand(m, n, generator=gen) < density)
    J += torch.eye(m, n, dtype=torch.float64)  # full column rank
    return J, torch.randn(m, generator=gen, dtype=torch.float64)


def as_layout(J, layout):
    return {
        "dense": lambda: J,
        "coo": J.to_sparse_coo,
        "csr": J.to_sparse_csr,
        "csc": J.to_sparse_csc,
    }[layout]()


def model_of(J, r):
    return LocalQuadraticModel.from_jacobian(0.5 * torch.dot(r, r), r, J)


@CSR_BETA
@pytest.mark.parametrize("layout", LAYOUTS)
def test_a_jacobian_model_of_any_layout_matches_the_dense_one(layout):
    J, r = random_problem(40, 6)
    model = model_of(as_layout(J, layout), r)
    v = torch.arange(6, dtype=torch.float64)
    assert torch.allclose(model.g, J.T @ r)
    assert torch.allclose(model.diag(), (J.T @ J).diagonal())
    assert torch.allclose(model.matvec(v), J.T @ J @ v)
    assert model._is_finite() and model._H is None
    assert torch.allclose(model.H.to_dense() if model.H.layout != torch.strided else model.H, J.T @ J)
    assert torch.allclose(model.diag(), (J.T @ J).diagonal())  # now from the formed H
    normal = model._as_normal()
    assert normal.J is None and normal.capabilities == BASIC


@CSR_BETA
@pytest.mark.parametrize("layout", ["coo", "csr", "csc"])
def test_a_sparse_jacobian_model_survives_the_move_to_the_solve_dtype(layout):
    J, r = random_problem(20, 4)
    moved = model_of(as_layout(J, layout), r)._to("cpu", torch.float32)
    assert moved.J is not None and moved.J.dtype == torch.float32 and moved.J.layout == as_layout(J, layout).layout


def test_column_norms_square_the_sum_of_duplicates_not_the_squares():
    indices = torch.tensor([[0, 0, 1], [0, 0, 1]])  # (0, 0) is stored twice: 1 + 2
    J = torch.sparse_coo_tensor(
        indices, torch.tensor([1.0, 2.0, 5.0], dtype=torch.float64), (2, 2), check_invariants=True
    )
    assert not J.is_coalesced()
    torch.testing.assert_close(column_sq_norms(J), torch.tensor([9.0, 25.0], dtype=torch.float64))


@CSR_BETA
def test_entries_cast_int32_indices_to_int64():
    J, _ = random_problem(10, 4)
    for sparse in (J.to_sparse_csr(), J.to_sparse_csc()):
        rows, cols, values = entries(sparse)
        assert rows.dtype == cols.dtype == torch.int64 and values.numel() == sparse.values().numel()
    square = J[:4]
    for sparse in (square.to_sparse_csr(), square.to_sparse_csc()):
        assert torch.allclose(diagonal(sparse), square.diagonal())


@NEEDS_LSMR
@CSR_BETA
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("uniform", [True, False])
def test_lsmr_solver_matches_the_normal_equations(layout, uniform):
    J, r = random_problem(60, 8)
    model = model_of(as_layout(J, layout), r)
    damping = (
        torch.full((8,), 0.3, dtype=torch.float64) if uniform else torch.linspace(0.05, 2.0, 8, dtype=torch.float64)
    )
    expected = torch.linalg.solve(J.T @ J + torch.diag(damping), -J.T @ r)
    solver = piazzi.lsmr_solver(atol=1e-14, btol=1e-14, max_iter=200)
    d = model._solve(damping, solver)
    torch.testing.assert_close(d, expected, rtol=1e-8, atol=1e-10)
    assert model._H is None  # J^T J was never formed


@NEEDS_LSMR
def test_lsmr_solver_with_a_wide_jacobian():
    J, r = random_problem(4, 9)
    model = model_of(J, r)
    damping = torch.full((9,), 0.5, dtype=torch.float64)
    expected = torch.linalg.solve(J.T @ J + torch.diag(damping), -J.T @ r)
    d = model._solve(damping, piazzi.lsmr_solver(atol=1e-14, btol=1e-14, max_iter=100))
    torch.testing.assert_close(d, expected, rtol=1e-8, atol=1e-10)


@NEEDS_LSMR
def test_lsmr_needs_the_jacobian():
    model = LocalQuadraticModel.from_normal(torch.tensor(0.0), torch.ones(2), torch.eye(2))
    with pytest.raises(ValueError, match=r"needs.*J"):
        model._solve(torch.zeros(2), piazzi.lsmr_solver())


def exp_problem():
    t = torch.linspace(0, 4, 30, dtype=torch.float64)
    y = 2.5 * torch.exp(-1.3 * t) + 0.01 * torch.sin(7 * t)
    return (lambda th: th[0] * torch.exp(-th[1] * t) - y), torch.tensor([1.0, 0.5], dtype=torch.float64)


@NEEDS_LSMR
@pytest.mark.parametrize("method", ["lm", "gn"])
@pytest.mark.parametrize("damping", ["identity", "marquardt"])
def test_least_squares_with_lsmr_reaches_the_same_minimum(method, damping):
    fun, x0 = exp_problem()
    options = {"method": method, "damping": damping, "step_tol": 1e-8}
    dense = piazzi.least_squares(fun, x0, **options)
    lsmr = piazzi.least_squares(fun, x0, linear_solver="lsmr", **options)
    assert dense.converged and lsmr.converged, (dense.message, lsmr.message)
    torch.testing.assert_close(lsmr.x, dense.x, rtol=1e-5, atol=1e-7)


@NEEDS_LSMR
@CSR_BETA
@pytest.mark.parametrize("layout", ["coo", "csr"])
@pytest.mark.parametrize("method", ["lm", "gn"])
def test_a_sparse_jacobian_system_with_lsmr_matches_the_normal_equations(layout, method):
    """The residuals are linear in x, so every solver reaches the same least-squares solution."""
    J, b = random_problem(80, 10, seed=2)
    Js = as_layout(J, layout)

    def system(x):
        r = J @ x - b
        return LocalQuadraticModel.from_jacobian(0.5 * torch.dot(r, r), r, Js)

    x0 = torch.zeros(10, dtype=torch.float64)
    exact = torch.linalg.lstsq(J, b[:, None]).solution[:, 0]
    options = {"method": method, "step_tol": 1e-10, "max_iter": 50}
    via_lsmr = piazzi.gauss_newton(system, x0, linear_solver="lsmr", **options)
    via_cg = piazzi.gauss_newton(system, x0, **options)  # the default for a sparse H, formed from the sparse J
    for res in (via_lsmr, via_cg):
        torch.testing.assert_close(res.x, exact, rtol=1e-5, atol=1e-6)


@NEEDS_LSMR
def test_lsmr_is_better_conditioned_than_the_normal_equations():
    """On the ill-conditioned Vandermonde fit (cond(J) about 1e8), LSMR ends closer to the solution."""
    t = torch.linspace(0, 1, 40, dtype=torch.float64)
    V = torch.stack([t**k for k in range(12)], dim=1)
    y = V @ torch.ones(12, dtype=torch.float64)
    exact = torch.linalg.lstsq(V, y[:, None], driver="gelsd").solution[:, 0]

    def fun(c):
        return V @ c - y

    x0 = torch.zeros(12, dtype=torch.float64)
    kwargs = {"method": "gn", "gn_ridge": 1e-14, "step_tol": 1e-14, "max_iter": 100}
    dense = piazzi.least_squares(fun, x0, **kwargs)
    lsmr = piazzi.least_squares(
        fun, x0, linear_solver=piazzi.lsmr_solver(atol=1e-14, btol=1e-14, max_iter=200), **kwargs
    )
    assert (lsmr.x - exact).norm().item() < (dense.x - exact).norm().item()


def test_lsmr_solver_validates_its_arguments():
    pytest.importorskip("torchsparsegradutils")
    with pytest.raises(ValueError, match="non-negative"):
        piazzi.lsmr_solver(atol=-1.0)
    with pytest.raises(ValueError, match="max_iter"):
        piazzi.lsmr_solver(max_iter=0)


def test_lsmr_solver_without_the_extra_says_how_to_install_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "torchsparsegradutils.utils", None)
    with pytest.raises(ImportError, match=r"piazzi\[sparse\]"):
        piazzi.lsmr_solver()
