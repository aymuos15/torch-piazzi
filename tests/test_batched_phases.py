"""The vectorised phases of batched Levenberg-Marquardt, against the problems' generators.

With ``vectorised=True`` the problems advance together in tensor operations, and a problem that meets a rule that the
phases leave to its generator is handed to it, resumed where it was (``piazzi._phases``). Each problem must then take
the path that its generator takes in a batched run without the phases (``vectorised=False``): on the small problems
here, whose batched reductions round as the generator's do, the same path bit for bit, hand-offs included.
"""

import collections

import pytest
import torch
from test_batched_least_squares import (
    exponential,
    exponential_batch,
    exponential_jac,
    exponential_system,
    exponential_value,
    path,
)

import piazzi
import piazzi._batched as batched
import piazzi._levenberg_marquardt as lm

OPTIONS = [{}, {"damping": "marquardt"}, {"tau": 1e-14}, {"tau": 0.0}]


@pytest.fixture
def hand_offs(monkeypatch):
    """The number of problems that the phases hand to their generators."""
    count = collections.Counter()

    class Counted(lm.LevenbergMarquardtResume):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            count["n"] += 1

    monkeypatch.setattr(lm, "LevenbergMarquardtResume", Counted)
    return count


def same_runs(a, b):
    assert [path(a.row(i)) for i in range(len(a))] == [path(b.row(i)) for i in range(len(b))]
    assert torch.equal(a.x, b.x) and torch.equal(a.fun, b.fun)
    assert torch.equal(a.recorded_best_fun, b.recorded_best_fun)


@pytest.mark.parametrize("options", OPTIONS, ids=str)
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("noise", [0.0, 1e-8, 0.01])
def test_each_problem_takes_its_generators_path(options, dtype, noise, hand_offs):
    x0, args = exponential_batch(64, dtype=dtype, noise=noise)
    a = piazzi.least_squares_batched(exponential, x0, args=args, jac=exponential_jac, vectorised=False, **options)
    b = piazzi.least_squares_batched(exponential, x0, args=args, jac=exponential_jac, vectorised=True, **options)
    same_runs(a, b)


def test_problems_handed_off_continue_as_their_generators(hand_offs):
    """Noisy float32 fits end on the evidence at a minimiser ("step below the resolution of x", the noise-floor
    verdicts), which the generators weigh: those problems leave the phases and finish as their generators."""
    x0, args = exponential_batch(64, dtype=torch.float32, noise=0.01)
    a = piazzi.least_squares_batched(exponential, x0, args=args, jac=exponential_jac, vectorised=False)
    b = piazzi.least_squares_batched(exponential, x0, args=args, jac=exponential_jac, vectorised=True)
    same_runs(a, b)
    assert hand_offs["n"] >= 10
    assert "step below the resolution of x" in b.message


def test_a_failed_solve_is_handed_off(hand_offs):
    """No initial damping and a zero Jacobian column: the solve fails, and the generator raises the damping."""
    A = torch.tensor(
        [[[1.0, 0.0], [0.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]], [[2.0, 1.0], [1.0, 3.0]]], dtype=torch.float64
    )
    y = torch.tensor([[2.0, 0.0], [1.0, 2.0], [1.0, 1.0]], dtype=torch.float64)

    def residual(x, A, y):
        return (A @ x[..., None])[..., 0] - y

    def jacobian(x, A, y):
        return A

    x0 = torch.zeros(3, 2, dtype=torch.float64)
    a = piazzi.least_squares_batched(residual, x0, jac=jacobian, args=(A, y), tau=0.0, vectorised=False)
    b = piazzi.least_squares_batched(residual, x0, jac=jacobian, args=(A, y), tau=0.0, vectorised=True)
    same_runs(a, b)
    assert b.converged.all() and hand_offs["n"] >= 1


@pytest.mark.parametrize("options", OPTIONS, ids=str)
def test_the_phases_make_the_evaluations_of_the_generators(options, hand_offs):
    """Each problem's evaluations, logged by its row: as many as it counts, and exactly those of its generator, point
    by point (a hand-off answers the generator's requests of that iteration from the phases' own evaluations, so
    nothing is evaluated again)."""
    x0, (t, y) = exponential_batch(64, dtype=torch.float32, noise=0.01)
    ids = torch.arange(64)
    logs = {}
    for vectorised in (False, True):
        log = logs[vectorised] = collections.Counter()

        def system(x, t, y, ids, log=log):
            for i, point in zip(ids.tolist(), x.tolist(), strict=True):
                log["system", i, tuple(point)] += 1
            return exponential_system(x, t, y)

        def value_fun(x, t, y, ids, log=log):
            for i, point in zip(ids.tolist(), x.tolist(), strict=True):
                log["value", i, tuple(point)] += 1
            return exponential_value(x, t, y)

        res = piazzi.least_squares_system_batched(
            system, x0, args=(t, y, ids), value_fun=value_fun, vectorised=vectorised, **options
        )
        for kind, counts in (("system", res.n_system), ("value", res.n_fun)):
            per_row = collections.Counter()
            for (k, i, _), n in log.items():
                if k == kind:
                    per_row[i] += n
            assert [per_row[i] for i in range(64)] == counts.tolist()
    assert logs[True] == logs[False]
    assert hand_offs["n"] >= 1


def test_without_value_fun_every_trial_is_a_system():
    x0, args = exponential_batch(16, noise=0.01)
    a = piazzi.least_squares_system_batched(exponential_system, x0, args=args, tau=1e-14, vectorised=False)
    b = piazzi.least_squares_system_batched(exponential_system, x0, args=args, tau=1e-14, vectorised=True)
    same_runs(a, b)
    assert b.n_fun.sum() == 0


def test_calls_split_by_max_batch_give_the_same_runs():
    x0, args = exponential_batch(20, noise=0.01)
    a = piazzi.least_squares_batched(exponential, x0, args=args, vectorised=True)
    b = piazzi.least_squares_batched(exponential, x0, args=args, vectorised=True, max_batch=3)
    same_runs(a, b)


def test_stopping_rules_of_the_phases():
    """A non-finite start, max_iter, ftol and gtol, decided in the phases, as the generators decide them."""
    x0, args = exponential_batch(16, noise=0.01)
    x0[3] = float("nan")
    for options in ({"max_iter": 2}, {"ftol": 1e-3}, {"gtol": 1e-2}, {"max_rejections": 1, "tau": 1e-14}):
        a = piazzi.least_squares_batched(exponential, x0, args=args, vectorised=False, **options)
        b = piazzi.least_squares_batched(exponential, x0, args=args, vectorised=True, **options)
        assert [path(a.row(i)) for i in range(16)] == [path(b.row(i)) for i in range(16)], options
        assert torch.equal(a.x.isnan(), b.x.isnan())
        torch.testing.assert_close(a.x[~a.x.isnan()], b.x[~b.x.isnan()], rtol=0, atol=0)


def test_registration_on_se3_with_a_shared_x_scale():
    """A manifold (the batched plus of SE(3)) and a shared x_scale: the phases take each problem to its minimiser."""
    gen = torch.Generator().manual_seed(1)
    B = 12
    points = torch.randn(B, 10, 3, generator=gen, dtype=torch.float64)
    truth = piazzi.SE3().plus(
        torch.eye(4, dtype=torch.float64).expand(B, 4, 4).reshape(B, 16),
        0.3 * torch.randn(B, 6, generator=gen, dtype=torch.float64),
    )
    T = truth.reshape(B, 4, 4)
    moved = points @ T[:, :3, :3].mT + T[:, None, :3, 3]

    def residuals(x, points, moved):
        pose = x.reshape(-1, 4, 4)
        return (points @ pose[:, :3, :3].mT + pose[:, None, :3, 3] - moved).reshape(len(x), -1)

    x0 = torch.eye(4, dtype=torch.float64).expand(B, 4, 4).clone()
    scale = torch.tensor([1.0, 1.0, 1.0, 0.5, 0.5, 0.5], dtype=torch.float64)
    options = {"manifold": piazzi.SE3(), "x_scale": scale, "args": (points, moved)}
    a = piazzi.least_squares_batched(residuals, x0, vectorised=False, **options)
    b = piazzi.least_squares_batched(residuals, x0, vectorised=True, **options)
    assert b.converged.all() and a.message == b.message
    torch.testing.assert_close(b.x, T, atol=1e-8, rtol=0)
    torch.testing.assert_close(b.x, a.x, atol=1e-12, rtol=0)


def test_auto_runs_the_phases_from_sixteen_problems(monkeypatch):
    calls = []
    original = batched._lm_in_phases
    monkeypatch.setattr(batched, "_lm_in_phases", lambda *a, **k: calls.append(1) or original(*a, **k))
    for batch, expected in ((15, 0), (16, 1)):
        calls.clear()
        x0, args = exponential_batch(batch)
        piazzi.least_squares_batched(exponential, x0, args=args)
        assert len(calls) == expected


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"method": "dogleg"}, "method='dogleg'"),
        ({"bounds": (0.0, 5.0)}, "bounds"),
        ({"callback": lambda info: None}, "callback"),
        ({"verbose": True}, "callback or verbose"),
        ({"has_aux": True}, "has_aux"),
        ({"x_scale": torch.ones(8, 2, dtype=torch.float64)}, "x_scale per problem"),
        ({"linear_solver": "cg"}, "linear solver"),
        ({"max_line_search_iter": 3, "inexact_linear": True}, "inexact_linear"),
    ],
)
def test_vectorised_true_refuses_a_run_that_the_phases_do_not_cover(options, match):
    x0, args = exponential_batch(8)
    with pytest.raises(ValueError, match=match):
        piazzi.least_squares_batched(exponential, x0, args=args, vectorised=True, **options)


def test_the_checks_of_a_single_run_come_first():
    x0, args = exponential_batch(8)
    with pytest.raises(ValueError, match="damping"):
        piazzi.least_squares_batched(exponential, x0, args=args, vectorised=True, damping="unknown")
    with pytest.raises(ValueError, match="vectorised must be"):
        piazzi.least_squares_batched(exponential, x0, args=args, vectorised="yes")
