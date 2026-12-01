"""Check iterative solve counts and the opt-in forcing tolerance."""

import pytest
import torch

import piazzi


def quadratic():
    diagonal = torch.linspace(1.0, 10.0, 32, dtype=torch.float64)
    start = torch.zeros_like(diagonal)

    def system(x):
        r = x - 1
        return piazzi.LocalQuadraticModel.from_operator(
            0.5 * (r @ (diagonal * r)), diagonal * r, lambda v: diagonal * v
        )

    return system, start


@pytest.mark.parametrize("method", ["gn", "lm"])
@pytest.mark.parametrize("inexact", [False, True])
def test_reports_cg_iterations_and_uses_run_local_tolerance(monkeypatch, method, inexact):
    backend = pytest.importorskip("torchsparsegradutils.utils")
    real_cg = backend.linear_cg
    backend_calls = []

    def spy(*args, **kwargs):
        step, info = real_cg(*args, **kwargs)
        backend_calls.append((info.iterations, kwargs["tolerance"]))
        return step, info

    monkeypatch.setattr(backend, "linear_cg", spy)
    solver = piazzi.cg_solver(preconditioner=None, tol=1e-10)
    system, start = quadratic()
    trace = []

    def run(callback=None):
        return piazzi.least_squares_system(
            system,
            start,
            method=method,
            linear_solver=solver,
            inexact_linear=inexact,
            callback=callback,
            gtol=1e-9,
            step_tol=1e-8,
        )

    def record(info):
        trace.append(info)
        if len(trace) == 1:
            start_index = len(backend_calls)
            nested = run()
            assert nested.n_linear_iter == sum(count for count, _ in backend_calls[start_index:])
            del backend_calls[start_index:]

    res = run(record)
    assert res.converged, res.message
    torch.testing.assert_close(res.x, torch.ones_like(start))
    assert res.n_linear_iter == sum(count for count, _ in backend_calls) == trace[-1].n_linear_iter
    assert res.n_linear_iter > 0
    tolerances = [tol for _, tol in backend_calls]
    if inexact:
        assert tolerances[0] == 0.1 and min(tolerances) < tolerances[0]
    else:
        assert set(tolerances) == {1e-10}


@pytest.mark.parametrize("strategy", ["lsmr", "schur", "custom"])
def test_linear_iteration_coverage(strategy):
    j = torch.diag(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64))
    x0 = j.new_zeros(3)
    if strategy != "custom":
        pytest.importorskip("torchsparsegradutils")
    if strategy == "lsmr":
        solver = piazzi.lsmr_solver()
    elif strategy == "schur":
        solver = piazzi.iterative_schur_solver(n_eliminate=1, block_size=1)
    else:
        calls = []

        def solver(model, damping):
            calls.append(damping)
            return piazzi.dense_solver(model, damping)

    infos = []
    result = piazzi.least_squares(lambda x: j @ (x - 1), x0, linear_solver=solver, callback=infos.append, gtol=1e-9)
    assert result.converged, result.message
    assert result.n_linear_iter == infos[-1].n_linear_iter
    if strategy == "custom":
        assert calls and result.n_linear_iter == 0
    else:
        assert result.n_linear_iter > 0
