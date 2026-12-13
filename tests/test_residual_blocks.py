"""Tests of :class:`piazzi.ResidualBlocks` against the dense normal equations of :func:`piazzi.residual_model`."""

import pytest
import torch

import piazzi

N_CAM, N_PT = 3, 7
CAMERA = piazzi.Product(piazzi.SE3(), piazzi.Euclidean(1))  # a pose and a focal length: 17 entries, 7 tangent
POINT = piazzi.Euclidean(3)


def project(cam, pt, uv):
    T, f = cam[:16].reshape(4, 4), cam[16]
    P = T[:3, :3] @ pt + T[:3, 3]
    return f * P[:2] / P[2] - uv


def ba_problem(dtype=torch.float64, seed=0):
    """Cameras seeing points: x = the cameras (17 entries each) then the points (3 each), and the observations."""
    gen = torch.Generator().manual_seed(seed)
    cams = torch.zeros(N_CAM, 17, dtype=dtype)
    for c in range(N_CAM):
        T = torch.eye(4, dtype=dtype)
        T[:3, :3] = piazzi.so3_exp(0.1 * torch.randn(3, generator=gen, dtype=dtype))
        T[:3, 3] = torch.tensor([0.3 * c, -0.2 * c, 6.0], dtype=dtype)
        cams[c, :16], cams[c, 16] = T.reshape(-1), 1.0 + 0.1 * c
    pts = torch.randn(N_PT, 3, generator=gen, dtype=dtype)
    cam_idx, pt_idx = zip(*[(c, p) for p in range(N_PT) for c in range(N_CAM) if (p + c) % 3 != 2], strict=True)
    cam_idx, pt_idx = torch.tensor(cam_idx), torch.tensor(pt_idx)
    uv = torch.randn(len(cam_idx), 2, generator=gen, dtype=dtype)  # arbitrary measurements: the residuals are not 0
    x = torch.cat([cams.reshape(-1), pts.reshape(-1)])
    return x, cam_idx, pt_idx, uv


def blocks_of(cam_idx, pt_idx, uv, camera=CAMERA, **kwargs):
    return piazzi.ResidualBlocks(
        project, groups=[(camera, N_CAM), (POINT, N_PT)], index=[cam_idx, pt_idx], data=(uv,), **kwargs
    )


def reference(x, cam_idx, pt_idx, uv, camera=CAMERA, **kwargs):
    """The same problem as one residual vector, with a dense Jacobian and a Product manifold (a loop over blocks)."""
    n_cam = N_CAM * 17

    def residuals(x):
        cams, pts = x[:n_cam].reshape(N_CAM, 17), x[n_cam:].reshape(N_PT, 3)
        return torch.vmap(project)(cams[cam_idx], pts[pt_idx], uv).reshape(-1)

    manifold = piazzi.Product(*[camera] * N_CAM, *[POINT] * N_PT)
    return piazzi.residual_model(residuals, manifold=manifold, **kwargs)(x)


@pytest.mark.parametrize(
    "options",
    [{}, {"loss": "huber", "f_scale": 0.5}, {"loss": "cauchy", "f_scale": 0.5, "curvature": "scipy"}],
    ids=["linear", "huber-irls", "cauchy-scipy"],
)
def test_the_blocks_give_the_dense_normal_equations(options):
    x, cam_idx, pt_idx, uv = ba_problem()
    model = blocks_of(cam_idx, pt_idx, uv, **options).system(x)
    expected = reference(x, cam_idx, pt_idx, uv, **options)
    torch.testing.assert_close(model.loss, expected.loss)
    torch.testing.assert_close(model.g, expected.g, rtol=1e-8, atol=1e-10)
    torch.testing.assert_close(model.H.to_dense(), expected.H, rtol=1e-8, atol=1e-9)
    assert model.H.layout == torch.sparse_coo and model.H.is_coalesced()
    assert model.H.shape == (N_CAM * 7 + N_PT * 3,) * 2


def test_fixed_entries_of_a_block_are_left_out_of_the_tangent_space():
    """A Subset keeps the focal length fixed: the cameras have 6 tangent coordinates, not 7."""
    camera = piazzi.Product(piazzi.SE3(), piazzi.Subset(1, [0]))
    x, cam_idx, pt_idx, uv = ba_problem()
    blocks = blocks_of(cam_idx, pt_idx, uv, camera=camera)
    assert blocks.tangent_sizes == (N_CAM * 6, N_PT * 3) and blocks.tangent_size == N_CAM * 6 + N_PT * 3
    model = blocks.system(x)
    expected = reference(x, cam_idx, pt_idx, uv, camera=camera)
    torch.testing.assert_close(model.g, expected.g, rtol=1e-8, atol=1e-10)
    torch.testing.assert_close(model.H.to_dense(), expected.H, rtol=1e-8, atol=1e-9)


def pose_graph():
    """Six 2D points with relative measurements and a loop closure: a residual couples two blocks of one group."""
    gen = torch.Generator().manual_seed(2)
    i = torch.tensor([0, 1, 2, 3, 4, 0])
    j = torch.tensor([1, 2, 3, 4, 5, 5])
    measured = torch.randn(6, 2, generator=gen, dtype=torch.float64)
    x = torch.randn(12, generator=gen, dtype=torch.float64)
    return x, i, j, measured


def test_a_residual_that_couples_two_blocks_of_one_group():
    x, i, j, measured = pose_graph()
    blocks = piazzi.ResidualBlocks(
        lambda a, b, m: b - a - m,
        groups=[(piazzi.Euclidean(2), 6)],
        index=[i, j],
        data=(measured,),
        arguments=[0, 0],
    )
    model = blocks.system(x)

    def residuals(x):
        p = x.reshape(6, 2)
        return (p[j] - p[i] - measured).reshape(-1)

    expected = piazzi.residual_model(residuals)(x)
    torch.testing.assert_close(model.loss, expected.loss)
    torch.testing.assert_close(model.g, expected.g)
    torch.testing.assert_close(model.H.to_dense(), expected.H)
    # The blocks of two observations that share a point add up: no entry is stored twice.
    assert model.H._nnz() == len(set(map(tuple, model.H.indices().T.tolist())))


def test_the_value_is_the_loss_of_the_system():
    x, cam_idx, pt_idx, uv = ba_problem()
    for options in ({}, {"loss": "soft_l1", "f_scale": 0.3}):
        blocks = blocks_of(cam_idx, pt_idx, uv, **options)
        torch.testing.assert_close(blocks.value(x), blocks.system(x).loss)


def test_the_batched_manifold_matches_a_product_of_the_blocks():
    x, cam_idx, pt_idx, uv = ba_problem()
    blocks = blocks_of(cam_idx, pt_idx, uv)
    product = piazzi.Product(*[CAMERA] * N_CAM, *[POINT] * N_PT)
    gen = torch.Generator().manual_seed(5)
    delta = 0.1 * torch.randn(blocks.tangent_size, generator=gen, dtype=torch.float64)
    assert blocks.manifold.tangent_size(x) == product.tangent_size(x) == blocks.tangent_size
    y = blocks.manifold.plus(x, delta)
    torch.testing.assert_close(y, product.plus(x, delta))
    torch.testing.assert_close(blocks.manifold.minus(y, x), product.minus(y, x), atol=1e-12, rtol=0)
    torch.testing.assert_close(blocks.manifold.entry_scale(x), product.entry_scale(x))


def test_the_sparsity_pattern_is_computed_once():
    x, cam_idx, pt_idx, uv = ba_problem()
    blocks = blocks_of(cam_idx, pt_idx, uv)
    first = blocks.system(x)
    state = blocks._cache[x.device]
    second = blocks.system(x + 0.01)
    assert blocks._cache[x.device] is state and len(blocks._cache) == 1
    assert torch.equal(first.H.indices(), second.H.indices())
    assert not torch.equal(first.H.values(), second.H.values())


def test_a_run_with_the_blocks_reaches_a_zero_cost_and_the_schur_solver_gives_the_same_run():
    gen = torch.Generator().manual_seed(7)
    x_true, cam_idx, pt_idx, _ = ba_problem()
    cams, pts = x_true[: N_CAM * 17].reshape(N_CAM, 17), x_true[N_CAM * 17 :].reshape(N_PT, 3)
    uv = torch.vmap(project)(
        cams[cam_idx], pts[pt_idx], torch.zeros(len(cam_idx), 2, dtype=torch.float64)
    )  # exact observations
    blocks = blocks_of(cam_idx, pt_idx, uv)
    x0 = x_true.clone()
    x0[N_CAM * 17 :] += 0.05 * torch.randn(N_PT * 3, generator=gen, dtype=torch.float64)  # perturbed points
    options = {"manifold": blocks.manifold, "value_fun": blocks.value, "damping": "marquardt", "max_step": 1e3}
    dense = piazzi.least_squares_system(blocks.system, x0, method="lm", linear_solver="dense", **options)
    schur = piazzi.least_squares_system(
        blocks.system,
        x0,
        method="lm",
        linear_solver=piazzi.schur_solver(n_eliminate=blocks.tangent_sizes[-1], block_size=3),
        **options,
    )
    assert blocks.value(x0) > 1e-3 and dense.fun < 1e-12 and schur.fun < 1e-12
    assert (schur.n_iter, schur.n_system, schur.n_fun) == (dense.n_iter, dense.n_system, dense.n_fun)


def test_float32_and_data_in_another_dtype():
    x, cam_idx, pt_idx, uv = ba_problem()
    blocks = blocks_of(cam_idx, pt_idx, uv)  # the data stay float64
    expected = blocks.system(x)
    model = blocks.system(x.float())
    assert model.g.dtype == model.H.dtype == torch.float32
    torch.testing.assert_close(model.g.double(), expected.g, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(model.loss.double(), expected.loss, rtol=1e-4, atol=0)


def test_the_arguments_are_checked():
    _, cam_idx, pt_idx, uv = ba_problem()
    groups = [(CAMERA, N_CAM), (POINT, N_PT)]

    def build(**kwargs):
        args = {"residual": project, "groups": groups, "index": [cam_idx, pt_idx], "data": (uv,), **kwargs}
        return piazzi.ResidualBlocks(**args)

    with pytest.raises(ValueError, match="groups must not be empty"):
        build(groups=[])
    with pytest.raises(ValueError, match="fixed ambient_shape"):
        build(groups=[(piazzi.Euclidean(), N_CAM), (POINT, N_PT)])
    with pytest.raises(ValueError, match="at least one block"):
        build(groups=[(CAMERA, 0), (POINT, N_PT)])
    with pytest.raises(ValueError, match="one index tensor per group"):
        build(index=[cam_idx])
    with pytest.raises(ValueError, match="one of each per argument"):
        build(arguments=[0])
    with pytest.raises(ValueError, match="positions in groups"):
        build(arguments=[0, 5])
    with pytest.raises(ValueError, match=r"index\[1\] must have shape"):
        build(index=[cam_idx, pt_idx[:-1]])
    with pytest.raises(ValueError, match="integer tensor"):
        build(index=[cam_idx, pt_idx.double()])
    with pytest.raises(ValueError, match="outside the 7 blocks"):
        build(index=[cam_idx, pt_idx + 1])
    with pytest.raises(ValueError, match=r"data\[0\] must have"):
        build(data=(uv[:-1],))
    with pytest.raises(ValueError, match="curvature"):
        build(curvature="exact")
    with pytest.raises(ValueError, match="loss must be"):
        build(loss="nope")
    with pytest.raises(ValueError, match="x has 5 entries"):
        build().system(torch.zeros(5, dtype=torch.float64))


def test_no_observation_is_refused_with_a_clear_error():
    with pytest.raises(ValueError, match="at least one observation"):
        piazzi.ResidualBlocks(lambda p: p, groups=[(piazzi.Euclidean(2), 3)], index=[torch.empty(0, dtype=torch.long)])
    with pytest.raises(ValueError, match="one tensor per argument"):
        piazzi.ResidualBlocks(lambda p: p, groups=[(piazzi.Euclidean(2), 3)], index=[], arguments=[])


def test_float32_residual_with_scalar_arithmetic():
    """pytorch/pytorch#207479: a 0-d float32 tensor combined with a Python scalar gets float64 tangents under jacfwd.

    The blocks' Jacobians came out float64, and assembling the float32 system raised.
    """
    n = 4

    def residual(p, y):
        return torch.stack([2.0 * p[0] * p[1] - 1.0, p[0] - y])  # zero at p = (y, 1 / (2 y))

    data = torch.linspace(0.5, 2.0, n)
    blocks = piazzi.ResidualBlocks(residual, groups=[(piazzi.Euclidean(2), n)], index=[torch.arange(n)], data=(data,))
    x = torch.full((2 * n,), 0.5)
    model = blocks.system(x)
    assert model.g.dtype == torch.float32 and model.H.dtype == torch.float32
    # A dense solve: the default for a sparse H, cg_solver, needs the optional sparse extra.
    res = piazzi.least_squares_system(blocks.system, x, linear_solver="dense")
    assert res.converged, res.message


def test_the_blocks_manifold_takes_a_batch_of_points():
    """The manifold of ResidualBlocks follows the contract of every manifold: plus, minus and entry_scale on a batch of
    points, as one point at a time (it flattened a batch into one point before)."""
    gen = torch.Generator().manual_seed(0)
    groups = [(piazzi.SE3(), 2), (piazzi.Euclidean(3), 3)]
    blocks = piazzi.ResidualBlocks(
        lambda T, p: (p @ T[:3, :3].T + T[:3, 3]).reshape(-1),
        groups=groups,
        index=[torch.tensor([0, 1, 1]), torch.tensor([0, 1, 2])],
        data=(),
    )
    M = blocks.manifold
    one = torch.cat([torch.eye(4, dtype=torch.float64).reshape(-1)] * 2 + [torch.zeros(9, dtype=torch.float64)])
    t = M.tangent_size(one)
    delta = 0.3 * torch.randn(5, t, generator=gen, dtype=torch.float64)
    x = torch.stack([M.plus(one, d) for d in delta])
    step = 0.1 * torch.randn(5, t, generator=gen, dtype=torch.float64)
    moved = M.plus(x, step)
    torch.testing.assert_close(moved, torch.stack([M.plus(a, d) for a, d in zip(x, step, strict=True)]), rtol=0, atol=0)
    torch.testing.assert_close(M.minus(moved, x), torch.stack([M.minus(b, a) for a, b in zip(x, moved, strict=True)]))
    torch.testing.assert_close(M.entry_scale(x), torch.stack([M.entry_scale(a) for a in x]), rtol=0, atol=0)
