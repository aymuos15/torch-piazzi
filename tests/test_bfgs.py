"""Tests of piazzi.bfgs, the dense-inverse-Hessian variant of lbfgs."""

import pytest
import torch
from problems import rosen

import piazzi
from piazzi._lbfgs import DenseMemory, LimitedMemory

LINE_SEARCHES = ["armijo", "strong_wolfe", "hager_zhang"]


def ill_conditioned_quadratic(n=20):
    """A convex quadratic with eigenvalues from 1 to 1e3, a random rotation and its minimiser."""
    gen = torch.Generator().manual_seed(0)
    q, _ = torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=torch.float64))
    a = q @ torch.diag(torch.logspace(0, 3, n, dtype=torch.float64)) @ q.T
    target = torch.randn(n, generator=gen, dtype=torch.float64)
    return (lambda x: 0.5 * (x - target) @ a @ (x - target)), target


@pytest.mark.parametrize("line_search", LINE_SEARCHES)
def test_bfgs_minimises_rosenbrock(line_search):
    res = piazzi.bfgs(rosen, torch.tensor([-1.2, 1.0], dtype=torch.float64), line_search=line_search)
    assert res.converged
    assert torch.allclose(res.x, torch.ones(2, dtype=torch.float64), atol=1e-4)


def test_dense_memory_satisfies_the_secant_equation_and_stays_positive_definite():
    gen = torch.Generator().manual_seed(1)
    a = torch.randn(6, 6, generator=gen, dtype=torch.float64)
    a = a @ a.T + torch.eye(6, dtype=torch.float64)  # the Hessian of a quadratic
    mem = DenseMemory()
    assert not mem
    for _ in range(4):
        s = torch.randn(6, generator=gen, dtype=torch.float64)
        mem.update(s, a @ s)
        assert mem.H is not None
        assert torch.allclose(mem.H @ (a @ s), s)  # H y = s for the latest pair
        assert torch.allclose(mem.H, mem.H.T)
        assert torch.linalg.eigvalsh(mem.H).min() > 0
    mem.clear()
    assert not mem


def test_dense_and_limited_memory_agree_after_one_pair_and_both_descend_after_several():
    gen = torch.Generator().manual_seed(2)
    a = torch.randn(5, 5, generator=gen, dtype=torch.float64)
    a = a @ a.T + torch.eye(5, dtype=torch.float64)
    g = torch.randn(5, generator=gen, dtype=torch.float64)
    dense, limited = DenseMemory(), LimitedMemory(10)
    for k in range(3):
        s = torch.randn(5, generator=gen, dtype=torch.float64)
        dense.update(s, a @ s)
        limited.update(s, a @ s)
        if k == 0:  # both start from (s.y / y.y) I, so they are the same matrix
            assert torch.allclose(dense.direction(g), limited.direction(g))
    assert torch.dot(g, dense.direction(g)) < 0
    assert torch.dot(g, limited.direction(g)) < 0


def test_limited_memory_reuses_pair_coefficients_and_evicts_them_with_the_pairs(monkeypatch):
    steps = torch.tensor([[1.0, 2.0], [2.0, 1.0], [1.0, -1.0]], dtype=torch.float64)
    pairs = tuple(zip(steps.unbind(), (steps * steps.new_tensor([2.0, 3.0])).unbind(), strict=True))
    gradient = steps.new_tensor([2.0, -1.0])
    memory = LimitedMemory(2)
    for s, y in pairs[:2]:
        memory.update(s, y)
    first_direction = memory.direction(gradient)

    pair_products = []
    dot = torch.dot

    def track_dot(left, right):
        if any((left is s and right is y) or (left is y and right is s) or left is right is y for s, y in pairs):
            pair_products.append((left, right))
        return dot(left, right)

    monkeypatch.setattr(torch, "dot", track_dot)
    torch.testing.assert_close(memory.direction(gradient), first_direction, rtol=0, atol=0)
    assert not pair_products

    memory.update(*pairs[-1])
    fresh = LimitedMemory(2)
    for pair in pairs[1:]:
        fresh.update(*pair)
    torch.testing.assert_close(memory.direction(gradient), fresh.direction(gradient), rtol=0, atol=0)

    memory.clear()
    torch.testing.assert_close(memory.direction(gradient), -gradient, rtol=0, atol=0)
    memory.update(*pairs[0])
    fresh.clear()
    fresh.update(*pairs[0])
    torch.testing.assert_close(memory.direction(gradient), fresh.direction(gradient), rtol=0, atol=0)


def test_bfgs_needs_no_more_iterations_than_lbfgs_on_an_ill_conditioned_quadratic():
    fun, target = ill_conditioned_quadratic()
    x0 = torch.zeros(20, dtype=torch.float64)
    full = piazzi.bfgs(fun, x0, line_search="strong_wolfe", max_iter=500, step_tol=1e-12, max_step=float("inf"))
    limited = piazzi.lbfgs(
        fun, x0, history_size=3, line_search="strong_wolfe", max_iter=500, step_tol=1e-12, max_step=float("inf")
    )
    assert full.converged and torch.allclose(full.x, target, atol=1e-6)
    assert full.n_fun_grad < limited.n_fun_grad


@pytest.mark.parametrize("scale", [1e-9, 1.0, 1e9])
def test_bfgs_is_scale_invariant(scale):
    res = piazzi.bfgs(lambda x: scale * rosen(x), torch.tensor([-1.2, 1.0], dtype=torch.float64), max_iter=500)
    assert torch.allclose(res.x, torch.ones(2, dtype=torch.float64), atol=1e-4)


def test_bfgs_float32_converges():
    res = piazzi.bfgs(rosen, torch.tensor([-1.2, 1.0]), max_iter=200)
    assert res.converged
    assert torch.allclose(res.x, torch.ones(2), atol=1e-3)


def test_bfgs_on_a_manifold_with_x_scale():
    manifold = piazzi.SE3()
    target = manifold.plus(torch.eye(4, dtype=torch.float64), torch.tensor([3.0, -2.0, 1.0, 0.2, -0.1, 0.3]).double())

    def fun(T):
        return ((T - target) ** 2).sum()

    start = torch.eye(4, dtype=torch.float64)
    res = piazzi.bfgs(fun, start, manifold=manifold, x_scale=torch.tensor([10.0] * 3 + [1.0] * 3), max_iter=200)
    assert res.converged
    assert torch.allclose(res.x, target, atol=1e-4)


def test_bfgs_reports_counts():
    res = piazzi.bfgs(rosen, torch.tensor([-1.2, 1.0], dtype=torch.float64), max_iter=500)
    assert res.n_fun_grad > 0 and res.n_fun >= 0
    assert res.n_system == 0


@pytest.mark.parametrize("line_search", LINE_SEARCHES)
def test_a_failed_line_search_discards_the_matrix_and_the_run_recovers(line_search, monkeypatch):
    cleared = []
    original = DenseMemory.clear
    monkeypatch.setattr(DenseMemory, "clear", lambda self: (cleared.append(self.H is not None), original(self)))
    evaluations = []

    def fun(x):
        evaluations.append(1)
        # Every trial of one line search (up to max_backtracks + 1 = 11) is not finite, a few iterations in.
        return rosen(x) * float("inf") if 6 <= len(evaluations) <= 20 else rosen(x)

    seen = []
    res = piazzi.bfgs(
        fun, torch.tensor([-1.2, 1.0], dtype=torch.float64), line_search=line_search, max_iter=300, callback=seen.append
    )
    assert any(not info.accepted for info in seen)
    assert True in cleared  # the matrix existed when the search failed, and was discarded
    assert res.converged and torch.allclose(res.x, torch.ones(2, dtype=torch.float64), atol=1e-4)


def test_a_non_finite_start_stops_at_once():
    res = piazzi.bfgs(lambda x: x.sum() * float("nan"), torch.zeros(3))
    assert not res.converged and res.n_iter == 0


def test_bfgs_callback_sees_every_iteration_and_can_stop():
    seen = []
    res = piazzi.bfgs(
        rosen,
        torch.tensor([-1.2, 1.0], dtype=torch.float64),
        callback=lambda info: seen.append(info) or len(seen) == 3,
    )
    assert res.message == "stopped by callback" and len(seen) == 3


def test_minimize_runs_bfgs_with_x_scale_and_rejects_bounds():
    x0 = torch.tensor([-1.2, 1.0], dtype=torch.float64)
    res = piazzi.minimize(rosen, x0, "bfgs", x_scale=1.0, options={"max_iter": 200})
    assert res.converged
    assert "bfgs" in piazzi.MINIMIZE_METHODS
    with pytest.raises(ValueError, match="bounds"):
        piazzi.minimize(rosen, x0, "bfgs", bounds=(-2.0, 2.0))


@pytest.mark.parametrize("history_size", [0, -1])
def test_lbfgs_rejects_a_history_size_below_one(history_size):
    with pytest.raises(ValueError, match="history_size"):
        piazzi.lbfgs(rosen, torch.zeros(2), history_size=history_size)


@pytest.mark.parametrize("bounds", [None, (-2.0, 2.0)])
def test_lbfgs_rejects_history_size_none_instead_of_running_bfgs(bounds):
    with pytest.raises(TypeError, match=r"piazzi\.bfgs"):
        piazzi.lbfgs(rosen, torch.zeros(2), history_size=None, bounds=bounds)
