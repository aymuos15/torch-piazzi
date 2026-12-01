"""Solver selection, execution and scoring for benchmark reports."""

from __future__ import annotations

import importlib
import importlib.util
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import torch

import piazzi

from ._problem import BenchmarkProblem

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Solver:
    """An adapter supported by the benchmark runner."""

    method: str
    kind: str
    backend: str = "native"
    dependencies: tuple[str, ...] = ()
    bounded: bool = False
    options: dict[str, Any] = field(default_factory=dict)

    def unavailable(self, problem: BenchmarkProblem) -> str | None:
        """The reason this solver cannot run the problem, if any."""
        missing = [name for name in self.dependencies if importlib.util.find_spec(name) is None]
        if missing:
            return "missing optional dependency: " + ", ".join(missing)
        if problem.bounds is not None and not self.bounded:
            return "solver does not support bounds"
        if self.kind != "scalar" and problem.fun is None:
            return "solver requires residuals"
        if self.kind == "schur" and problem.blocks is None:
            return "solver requires residual blocks"
        if (
            problem.blocks is not None
            and self.kind != "schur"
            and not (self.backend == "native" and self.method in ("lbfgs", "hzcg"))
        ):
            return "problem requires sparse equations or a limited-memory scalar solver"
        if problem.manifold is not None and self.backend != "native":
            return "backend does not support piazzi manifolds"
        if problem.manifold is not None and self.method == "trf":
            return "TRF does not support manifolds"
        return None


SOLVERS = {
    "lm": Solver("lm", "residual"),
    "gn": Solver("gn", "residual"),
    "dogleg": Solver("dogleg", "residual"),
    "trf": Solver("trf", "residual", bounded=True),
    "lm-qr": Solver("lm", "residual", options={"linear_solver": "qr"}),
    "lm-lsmr": Solver("lm", "residual", dependencies=("torchsparsegradutils",), options={"linear_solver": "lsmr"}),
    "lm-schur": Solver("lm", "schur", options={"damping": "marquardt", "max_step": 1e3}),
    "lm-iterative-schur": Solver(
        "lm", "schur", dependencies=("torchsparsegradutils",), options={"damping": "marquardt", "max_step": 1e3}
    ),
    "lbfgs": Solver("lbfgs", "scalar", bounded=True),
    "bfgs": Solver("bfgs", "scalar"),
    **{
        f"scipy-{method}": Solver(method, "scalar", "scipy", ("scipy",), method in ("l-bfgs-b", "nelder-mead"))
        for method in ("bfgs", "l-bfgs-b", "nelder-mead")
    },
    **{
        f"scipy-ls-{method}": Solver(method, "residual", "scipy", ("scipy",), method in ("trf", "dogbox"))
        for method in ("lm", "trf", "dogbox")
    },
    **{f"pypose-{method}": Solver(method, "residual", "pypose", ("pypose",)) for method in ("lm", "gn")},
    **{
        f"torchmin-{method}": Solver(method, "scalar", "torchmin", ("torchmin",))
        for method in ("bfgs", "l-bfgs", "cg", "newton-cg", "dogleg", "trust-ncg", "trust-krylov", "trust-exact")
    },
}
if "hzcg" in piazzi.MINIMIZE_METHODS:
    SOLVERS["hzcg"] = Solver("hzcg", "scalar")


def _objective(problem: BenchmarkProblem) -> Callable:
    """Use the same half squared norm for residual and scalar solvers."""
    residual = problem.fun
    if residual is None:
        return problem.objective

    def objective(x):
        return 0.5 * residual(x).square().sum()

    return objective


def _solve(problem: BenchmarkProblem, x0: torch.Tensor, name: str, solver: Solver, limit: int):
    if solver.backend == "native":
        if solver.kind == "scalar":
            return piazzi.minimize(
                _objective(problem),
                x0,
                solver.method,
                manifold=problem.manifold,
                bounds=problem.bounds,
                options={"max_iter": limit, **solver.options},
            )
        if solver.kind == "schur":
            assert problem.blocks is not None
            factory = piazzi.schur_solver if name == "lm-schur" else piazzi.iterative_schur_solver
            linear_solver = factory(n_eliminate=3 * problem.metadata["n_points"])
            return piazzi.least_squares_system(
                problem.blocks.system,
                x0,
                method=solver.method,
                manifold=problem.blocks.manifold,
                value_fun=problem.blocks.value,
                linear_solver=linear_solver,
                max_iter=limit,
                **solver.options,
            )
        assert problem.fun is not None  # unavailable() rejects residual solvers for scalar-only problems
        return piazzi.least_squares(
            problem.fun,
            x0,
            method=solver.method,
            manifold=problem.manifold,
            bounds=problem.bounds,
            max_iter=limit,
            **solver.options,
        )
    backend = importlib.import_module(f"piazzi.{solver.backend}")
    if solver.kind == "scalar":
        if solver.backend == "scipy":
            return backend.minimize(
                _objective(problem), x0, method=solver.method, bounds=problem.bounds, options={"maxiter": limit}
            )
        return backend.minimize(_objective(problem), x0, method=solver.method, max_iter=limit)
    if solver.backend == "scipy":
        options = {"method": solver.method, "max_nfev": limit}
        if problem.bounds is not None:
            options["bounds"] = problem.bounds
        return backend.least_squares(problem.fun, x0, **options)
    return backend.least_squares(problem.fun, x0, method=solver.method, max_iter=limit)


def _synchronise(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def run_case(problem: BenchmarkProblem, start: int, name: str, limit: int) -> dict[str, Any]:
    """Return one serialisable report row, including failures as data."""
    solver = SOLVERS[name]
    settings = {"method": solver.method, "backend": solver.backend, "budget": limit, **solver.options}
    row: dict[str, Any] = {
        "problem": problem.name,
        "solver": name,
        "start": start,
        "settings": settings,
        "objective": None,
        "dual_feas": None,
        "elapsed_time": None,
        "digits": None,
        "solved": False,
        "converged": False,
        "iter": 0,
        "n_fun_grad": 0,
        "n_fun": 0,
        "n_system": 0,
    }
    unavailable = solver.unavailable(problem)
    if unavailable:
        return dict(row, status="unsupported", message=unavailable)
    x0 = problem.starts[start].clone()
    _synchronise(x0.device)
    started = perf_counter()
    try:
        result = _solve(problem, x0, name, solver, limit)
        _synchronise(x0.device)
    except Exception as err:
        return dict(
            row, status="exception", message=f"{type(err).__name__}: {err}", elapsed_time=perf_counter() - started
        )
    elapsed = perf_counter() - started
    loss = result.fun.item()
    finite = math.isfinite(loss) and bool(torch.isfinite(result.x).all())
    digits = None
    threshold = 4.0
    if finite and problem.name.startswith("nist.strd.") and problem.x_star is not None:
        digits, threshold = problem.parameter_digits(result.x), 5.0
    elif finite and problem.optimal_cost is not None:
        digits = problem.log_relative_error(loss)
    if digits is not None and not math.isfinite(digits):
        digits = None
    if not finite:
        status = "non_finite"
    elif result.converged:
        status = "first_order"
    elif "max_iter" in result.message or "iterations has been exceeded" in result.message:
        status = "max_iter"
    else:
        status = "unknown"
    return dict(
        row,
        status=status,
        message=result.message,
        objective=loss if finite else None,
        elapsed_time=elapsed,
        digits=digits,
        solved=finite and (digits >= threshold if digits is not None else result.converged),
        converged=bool(result.converged),
        iter=result.n_iter,
        n_fun_grad=result.n_fun_grad,
        n_fun=result.n_fun,
        n_system=result.n_system,
    )
