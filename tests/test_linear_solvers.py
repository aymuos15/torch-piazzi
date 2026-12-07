import importlib.util
import sys

import pytest
import torch

import piazzi
from piazzi._sparse import diagonal, matvec

D = torch.float64


def model(H, g):
    return piazzi.LocalQuadraticModel(torch.tensor(0.0, dtype=D), g, H)


CSR_BETA = pytest.mark.filterwarnings("ignore:Sparse (CSR|CSC|BSR|BSC) tensor support is in beta:UserWarning")
# cg_solver, the default solver for a sparse H, needs the optional "sparse" extra.
NEEDS_CG = pytest.mark.skipif(
    importlib.util.find_spec("torchsparsegradutils") is None, reason="needs torchsparsegradutils (piazzi[sparse])"
)


def exp_problem():
    t = torch.linspace(0, 4, 40, dtype=D)
    y = 2.5 * torch.exp(-1.3 * t)
    return (lambda th: th[0] * torch.exp(-th[1] * t) - y), torch.tensor([1.0, 0.5], dtype=D)


def spd(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(n, n, generator=g, dtype=D)
    H = A @ A.T + 0.1 * torch.eye(n, dtype=D)
    H[H.abs() < 0.5] = 0  # make it sparse-ish, then restore definiteness
    return H + n * torch.eye(n, dtype=D)


@CSR_BETA
@pytest.mark.parametrize("layout", ["coo", "csr", "csc"])
def test_diagonal_and_matvec_sparse(layout):
    H = spd(12)
    Hs = {"coo": H.to_sparse_coo, "csr": H.to_sparse_csr, "csc": H.to_sparse_csc}[layout]()
    v = torch.arange(12, dtype=D)
    torch.testing.assert_close(diagonal(Hs), H.diagonal())
    torch.testing.assert_close(matvec(Hs, v), H @ v)


@CSR_BETA
@pytest.mark.parametrize("layout", ["coo", "csr", "csc"])
def test_diagonal_reads_each_layout(layout):
    H = spd(40, 3)
    H[5] = 0  # an empty row: its diagonal entry is zero
    H[:, 5] = 0
    Hs = {"coo": H.to_sparse_coo, "csr": H.to_sparse_csr, "csc": H.to_sparse_csc}[layout]()
    torch.testing.assert_close(diagonal(Hs), H.diagonal())


def test_diagonal_sums_the_duplicates_of_an_uncoalesced_coo_without_coalescing():
    indices = torch.tensor([[0, 1, 1, 0, 1], [0, 1, 1, 1, 0]])
    H = torch.sparse_coo_tensor(
        indices, torch.tensor([1.0, 2.0, 3.0, 9.0, 9.0], dtype=D), (2, 2), check_invariants=True
    )
    assert not H.is_coalesced()
    torch.testing.assert_close(diagonal(H), torch.tensor([1.0, 5.0], dtype=D))
    assert not H.is_coalesced()  # diagonal did not coalesce (and so sort and copy) the caller's matrix


@NEEDS_CG
@CSR_BETA
@pytest.mark.parametrize("preconditioner", ["jacobi", None, "block"])
def test_cg_solver_matches_dense(preconditioner):
    H, g = spd(30, 1), torch.linspace(-1, 1, 30, dtype=D)
    damping = torch.full((30,), 0.3, dtype=D)
    if preconditioner == "block":

        def preconditioner(H, damping):
            M = torch.linalg.inv(H.to_dense() + torch.diag(damping))
            return lambda v: M @ v

    solver = piazzi.cg_solver(tol=1e-12, max_iter=200, preconditioner=preconditioner)
    expected = piazzi.dense_solver(model(H, g), damping)
    torch.testing.assert_close(solver(model(H.to_sparse_coo(), g), damping), expected, atol=1e-9, rtol=0)
    torch.testing.assert_close(piazzi.dense_solver(model(H.to_sparse_csr(), g), damping), expected)


@NEEDS_CG
def test_cg_solver_inexact_step_is_silent():
    H, g = spd(30, 2), torch.ones(30, dtype=D)
    d = piazzi.cg_solver(tol=1e-14, max_iter=2)(model(H.to_sparse_coo(), g), torch.zeros(30, dtype=D))
    assert torch.isfinite(d).all()  # no warning (pytest turns warnings into errors)


def test_cg_solver_rejects_bad_preconditioner():
    with pytest.raises(ValueError, match="preconditioner"):
        piazzi.cg_solver(preconditioner="ilu")


@NEEDS_CG
@CSR_BETA
@pytest.mark.parametrize("method", ["lm", "gn"])
@pytest.mark.parametrize("damping", ["identity", "marquardt"])
@pytest.mark.parametrize("layout", ["coo", "csr"])
def test_gauss_newton_with_sparse_hessian(method, damping, layout):
    fun, x0 = exp_problem()
    dense_system = piazzi.residual_model(fun)

    def sparse_system(x):
        m = dense_system(x)
        return m.loss, m.g, m.H.to_sparse_coo() if layout == "coo" else m.H.to_sparse_csr()

    kwargs = {"method": method, "damping": damping, "step_tol": 1e-10}
    a = piazzi.gauss_newton(dense_system, x0, **kwargs)
    b = piazzi.gauss_newton(sparse_system, x0, **kwargs)  # default sparse solver: CG
    c = piazzi.gauss_newton(sparse_system, x0, linear_solver=piazzi.dense_solver, **kwargs)
    expected = torch.tensor([2.5, 1.3], dtype=D)
    for res in (a, b, c):
        assert res.converged, res.message
        torch.testing.assert_close(res.x, expected, atol=1e-6, rtol=0)
    torch.testing.assert_close(a.x, c.x)
    assert a.n_iter == c.n_iter


def test_marquardt_damping_handles_badly_scaled_parameters():
    """A model whose two parameters differ in scale by 1e4: Marquardt damping is scale-free."""
    t = torch.linspace(0, 4, 40, dtype=D)
    y = 2.5e4 * torch.exp(-1.3 * t)

    def fun(th):
        return th[0] * torch.exp(-th[1] * t) - y

    x0 = torch.tensor([1.0e4, 0.5], dtype=D)
    res = {
        d: piazzi.least_squares(fun, x0, damping=d, max_step=1e6, step_tol=1e-10, max_iter=200)
        for d in ("identity", "marquardt")
    }
    for r in res.values():
        torch.testing.assert_close(r.x, torch.tensor([2.5e4, 1.3], dtype=D), rtol=1e-8, atol=0)
    assert res["marquardt"].n_iter < res["identity"].n_iter


def test_custom_linear_solver_is_used():
    fun, x0 = exp_problem()
    calls = []

    def solver(model, damping):
        calls.append(damping.shape)
        return piazzi.dense_solver(model, damping)

    res = piazzi.least_squares(fun, x0, linear_solver=solver)
    assert res.converged and calls and calls[0] == (2,)


def test_invalid_damping():
    fun, x0 = exp_problem()
    with pytest.raises(ValueError, match="damping"):
        piazzi.least_squares(fun, x0, damping="levenberg")


def test_cg_solver_rejects_non_positive_tol():
    with pytest.raises(ValueError, match="tol"):
        piazzi.cg_solver(tol=0.0)


@NEEDS_CG
def test_cg_solver_breakdown_falls_back_to_gradient_step():
    H = torch.zeros(3, 3, dtype=D).to_sparse_coo()  # damped system is singular: p^T A p = 0
    g = torch.tensor([1.0, -2.0, 0.5], dtype=D)
    d = piazzi.cg_solver(preconditioner=None)(model(H, g), torch.zeros(3, dtype=D))
    torch.testing.assert_close(d, -g)


@NEEDS_CG
@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "coo"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_block_jacobi_cg_matches_the_dense_step(sparse, dtype):
    H = spd(12).to(dtype)
    g = torch.linspace(-1, 1, 12, dtype=dtype)
    damping = torch.linspace(0.1, 0.4, 12, dtype=dtype)
    tol = 1e-6 if dtype == torch.float32 else 1e-10
    solver = piazzi.cg_solver(tol=tol, preconditioner="block-jacobi", preconditioner_block_size=3)
    blocked = model(H.to_sparse_coo() if sparse else H, g)
    for current_damping in (damping, 2 * damping):
        expected = piazzi.dense_solver(model(H, g), current_damping)
        torch.testing.assert_close(solver(blocked, current_damping), expected)


@NEEDS_CG
@pytest.mark.parametrize("kind", ["jacobi", "indefinite", "nonfinite"])
def test_model_preconditioner_can_use_an_operator_and_falls_back_if_invalid(kind):
    class Preconditioner:
        requires = frozenset({"matvec", "diag"})

        def prepare(self, model, damping):
            assert "H" not in model.capabilities
            inv_diag = 1.0 / (model.diag() + damping)

            def apply(v):
                if kind == "nonfinite":
                    return torch.full_like(v, float("nan"))
                scale = inv_diag if v.dim() == 1 else inv_diag[:, None]
                return (v if kind == "jacobi" else -v) * scale

            return apply

    H, g = spd(12), torch.linspace(-1, 1, 12, dtype=D)
    damping = torch.linspace(0.1, 0.4, 12, dtype=D)
    operator = piazzi.LocalQuadraticModel.from_operator(g.new_zeros(()), g, lambda v: H @ v, diag=H.diagonal())
    solver = piazzi.cg_solver(tol=1e-10, preconditioner=Preconditioner())
    # An invalid preconditioner gives the Jacobi-scaled gradient step, which shrinks as the damping grows.
    expected = piazzi.dense_solver(model(H, g), damping) if kind == "jacobi" else -g / (H.diagonal() + damping)
    counted = []
    step = operator._solve(damping, solver, report_iterations=counted.append)
    torch.testing.assert_close(step, expected)
    assert len(counted) == 1
    assert (counted[0] > 0) == (kind == "jacobi")


@NEEDS_CG
def test_invalid_model_preconditioner_without_a_diagonal_gives_a_step_that_shrinks_with_the_damping():
    # Levenberg-Marquardt shortens a rejected step by raising the damping: the fallback step must follow it, or LM
    # gets the same step back after every rejection.
    class Indefinite:
        requires = frozenset({"matvec"})

        def prepare(self, model, damping):
            return lambda v: -v

    H, g = spd(12), torch.linspace(-1, 1, 12, dtype=D)
    operator = piazzi.LocalQuadraticModel.from_operator(g.new_zeros(()), g, lambda v: H @ v)
    solver = piazzi.cg_solver(preconditioner=Indefinite())
    for mu in (0.5, 50.0):
        damping = torch.full((12,), mu, dtype=D)
        torch.testing.assert_close(solver(operator, damping), -g / mu)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_model_preconditioner_check_is_relative_to_the_scale_of_the_vectors(dtype):
    from piazzi._linear_solvers import _checked_preconditioner, _InvalidPreconditioner

    small = 0.1 * (torch.finfo(dtype).tiny * torch.finfo(dtype).eps) ** 0.5  # its square is below every subnormal
    # v * z underflows to zero for these vectors, but the identity is a valid preconditioner at any scale.
    for v in (torch.full((4,), small, dtype=dtype), torch.full((4, 2), small, dtype=dtype)):
        assert bool(((v * v).sum(0) == 0).all())
        torch.testing.assert_close(_checked_preconditioner(lambda x: x)(v), v)
    v = torch.tensor([1.0, -2.0, 0.5], dtype=dtype)
    for action in (lambda x: -x, torch.zeros_like):
        with pytest.raises(_InvalidPreconditioner):
            _checked_preconditioner(action)(v)
    torch.testing.assert_close(
        _checked_preconditioner(lambda x: x)(torch.zeros(3, dtype=dtype)), torch.zeros(3, dtype=dtype)
    )


@pytest.mark.parametrize("solve_dtype", [torch.float32, torch.float64])
def test_gauss_newton_solve_dtype_narrowing_and_widening(solve_dtype):
    fun, x0 = exp_problem()
    res = piazzi.least_squares(fun, x0.to(torch.float32 if solve_dtype == D else D), solve_dtype=solve_dtype)
    torch.testing.assert_close(res.x.double(), torch.tensor([2.5, 1.3], dtype=D), atol=1e-4, rtol=0)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple MPS")
def test_float64_problem_with_float32_solve_on_mps():
    fun, x0 = exp_problem()  # float64 on the CPU; MPS cannot hold float64 even briefly
    res = piazzi.least_squares(fun, x0, solve_device="mps", solve_dtype=torch.float32)
    assert res.converged, res.message
    torch.testing.assert_close(res.x, torch.tensor([2.5, 1.3], dtype=D), atol=1e-4, rtol=0)


def test_cg_solver_without_the_extra_says_how_to_install_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "torchsparsegradutils", None)  # makes the import fail
    monkeypatch.setitem(sys.modules, "torchsparsegradutils.utils", None)
    with pytest.raises(ImportError, match=r"piazzi\[sparse\]"):
        piazzi.cg_solver()


def test_all_finite_looks_at_the_stored_values_of_an_uncoalesced_coo():
    from piazzi._sparse import all_finite

    indices = torch.tensor([[0, 1, 1], [0, 1, 1]])
    for value, finite in [(2.0, True), (float("nan"), False), (float("inf"), False)]:
        H = torch.sparse_coo_tensor(indices, torch.tensor([1.0, 3.0, value], dtype=D), (2, 2), check_invariants=True)
        assert not H.is_coalesced()
        assert all_finite(H) is finite
        assert not H.is_coalesced()  # and nothing was sorted or copied to find out


@CSR_BETA
@pytest.mark.parametrize("layout", ["bsr", "bsc"])
def test_diagonal_falls_back_to_the_conversion_for_block_layouts(layout):
    H = spd(8)
    Hs = H.to_sparse_bsr((2, 2)) if layout == "bsr" else H.to_sparse_bsc((2, 2))
    torch.testing.assert_close(diagonal(Hs), H.diagonal())


def test_run_cg_reports_breakdown_and_invalid_preconditioner():
    from piazzi._linear_solvers import _InvalidPreconditioner, _run_cg

    def failing(error):
        def linear_cg(matmul, rhs, **kwargs):
            matmul(rhs)  # the initial residual, then one product of an iteration
            matmul(rhs)
            raise error

        return linear_cg

    rhs = torch.ones(2)
    for error, invalid in ((RuntimeError("CG breakdown"), False), (_InvalidPreconditioner(), True)):
        reported = []
        step, flag = _run_cg(failing(error), lambda v: v, rhs, 1e-6, 10, None, reported.append, None)
        assert step is None and flag is invalid
        assert reported == [1]  # the products made, less the initial residual
    with pytest.raises(RuntimeError, match="other"):
        _run_cg(failing(RuntimeError("other")), lambda v: v, rhs, 1e-6, 10, None, None, None)


def test_run_cg_loosens_the_tolerance_and_reports_iterations():
    from piazzi._linear_solvers import _run_cg

    seen = {}

    class Info:
        iterations = 3

    def linear_cg(matmul, rhs, tolerance, return_info, **kwargs):
        seen["tolerance"] = tolerance
        return (rhs, Info()) if return_info else rhs

    reported = []
    step, flag = _run_cg(linear_cg, lambda v: v, torch.ones(2), 1e-6, 10, None, reported.append, 1e-3)
    assert flag is False and torch.equal(step, torch.ones(2))
    assert seen["tolerance"] == 1e-3 and reported == [3]
