"""``piazzi.Scaled``: a manifold with rescaled tangent coordinates (#61)."""

import pytest
import torch

import piazzi
from piazzi._common import quiet_jvp_warnings

D = torch.float64
SCALE6 = torch.tensor([100.0] * 3 + [1.0] * 3)


def pose(seed=0, dtype=D):
    g = torch.Generator().manual_seed(seed)
    return piazzi.se3_exp(0.5 * torch.randn(6, generator=g, dtype=D)).to(dtype)


@pytest.mark.parametrize(
    ("base", "x", "size"),
    [
        (piazzi.SE3(), pose(), 6),
        (piazzi.SE3(pivot=[1.0, 2.0, 3.0], retraction="exp"), pose(1), 6),
        (piazzi.SO3(), pose(2)[:3, :3], 3),
        (piazzi.Euclidean(4), torch.arange(4.0, dtype=D), 4),
    ],
    ids=["se3", "se3-pivot-exp", "so3", "euclidean"],
)
@pytest.mark.parametrize("vector_scale", [False, True])
def test_plus_scales_the_tangent_and_minus_inverts_it(base, x, size, vector_scale):
    scale = torch.linspace(0.5, 20.0, size, dtype=D) if vector_scale else 7.0
    M = piazzi.Scaled(base, scale)
    y = 0.01 * torch.arange(1, size + 1, dtype=D)
    assert torch.allclose(M.plus(x, y), base.plus(x, torch.as_tensor(scale, dtype=D) * y), atol=1e-14)
    assert torch.allclose(M.minus(M.plus(x, y), x), y, atol=1e-12)
    assert M.plus(x, torch.zeros(size, dtype=D)).equal(x)
    assert M.tangent_size(x) == size and M.ambient_shape == base.ambient_shape
    assert torch.equal(M.entry_scale(x), base.entry_scale(x))


def test_the_jacobian_of_plus_is_the_base_jacobian_times_the_scale():
    base, x = piazzi.SE3(pivot=[1.0, 0.0, -1.0]), pose()
    M = piazzi.Scaled(base, SCALE6.to(D))
    zero = torch.zeros(6, dtype=D)
    with quiet_jvp_warnings():
        J_base = torch.func.jacfwd(lambda d: base.plus(x, d))(zero)
        J = torch.func.jacfwd(lambda d: M.plus(x, d))(zero)
    assert torch.allclose(J, J_base * SCALE6.to(D), atol=1e-12)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_scale_follows_the_dtype_of_the_tangent_vector(dtype):
    M = piazzi.Scaled(piazzi.SE3(), SCALE6.to(torch.float64))
    out = M.plus(pose(dtype=dtype), torch.full((6,), 0.01, dtype=dtype))
    assert out.dtype == dtype


def test_inside_a_product():
    M = piazzi.Product(piazzi.Scaled(piazzi.SE3(), SCALE6.to(D)), piazzi.Euclidean(2))
    x = M.join(pose(), torch.ones(2, dtype=D))
    delta = torch.arange(1, 9, dtype=D) * 0.01
    expected = M.join(piazzi.SE3().plus(pose(), SCALE6.to(D) * delta[:6]), torch.ones(2, dtype=D) + delta[6:])
    assert M.tangent_size(x) == 8
    assert torch.allclose(M.plus(x, delta), expected, atol=1e-14)


@pytest.mark.parametrize("scale", [0.0, -1.0, float("nan"), float("inf"), [1.0, 0.0], torch.ones(2, 2)])
def test_invalid_scales_are_rejected(scale):
    with pytest.raises(ValueError, match="scale must be"):
        piazzi.Scaled(piazzi.Euclidean(2), scale)


def test_a_scale_of_the_wrong_length_is_rejected_when_used():
    M = piazzi.Scaled(piazzi.SE3(), torch.ones(3))
    with pytest.raises(ValueError, match="3 entries"):
        M.plus(pose(), torch.zeros(6, dtype=D))


def registration_problem(dtype, seed=0):
    """Points about 100 units from the pivot, so that a radian moves them 100 times more than a unit of translation."""
    g = torch.Generator().manual_seed(seed)
    P = 100 * torch.randn(60, 3, generator=g, dtype=dtype)
    T_true = piazzi.se3_exp(torch.tensor([3.0, -2.0, 4.0, 0.05, -0.08, 0.04], dtype=dtype))
    Q = P @ T_true[:3, :3].T + T_true[:3, 3]

    def cost(T):
        return 0.5 * ((P @ T[:3, :3].T + T[:3, 3] - Q) ** 2).sum() / P.shape[0]

    def residual(T):
        return P @ T[:3, :3].T + T[:3, 3] - Q

    return cost, residual, T_true


@pytest.mark.parametrize(("dtype", "tol"), [(torch.float64, 1e-2), (torch.float32, 1e-2)])
def test_lbfgs_on_scaled_se3_needs_far_fewer_evaluations(dtype, tol):
    cost, _, T_true = registration_problem(dtype)
    x0 = torch.eye(4, dtype=dtype)
    runs = {}
    for name, M in {"plain": piazzi.SE3(), "scaled": piazzi.Scaled(piazzi.SE3(), SCALE6.to(dtype))}.items():
        runs[name] = piazzi.minimize(cost, x0, "lbfgs", manifold=M, options={"max_iter": 500, "max_step": 1e3})
        assert runs[name].converged
        assert (runs[name].x - T_true).abs().max().item() < tol
    assert runs["scaled"].n_fun_grad <= 0.5 * runs["plain"].n_fun_grad


@pytest.mark.parametrize("method", ["lm", "gn", "dogleg"])
def test_least_squares_finds_the_same_solution_with_and_without_scaling(method):
    _, residual, T_true = registration_problem(D)
    x0 = torch.eye(4, dtype=D)
    for M in (piazzi.SE3(), piazzi.Scaled(piazzi.SE3(), SCALE6.to(D))):
        kwargs = {} if method == "dogleg" else {"max_step": 1e3}
        res = piazzi.least_squares(residual, x0, method=method, manifold=M, max_iter=200, **kwargs)
        assert res.converged
        assert torch.allclose(res.x, T_true, atol=1e-6)


def test_finite_differences_step_in_the_scaled_coordinates():
    _, residual, T_true = registration_problem(torch.float32)
    M = piazzi.Scaled(piazzi.SE3(), SCALE6.to(torch.float32))
    res = piazzi.least_squares(
        piazzi.finite_difference(residual, manifold=M), torch.eye(4), manifold=M, max_step=1e3, max_iter=100
    )
    assert res.converged
    assert torch.allclose(res.x, T_true, atol=1e-2)
