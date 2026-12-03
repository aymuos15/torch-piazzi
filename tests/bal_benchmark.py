"""The Bundle Adjustment in the Large benchmark of the regression test: piazzi's solvers on the BAL subset.

The problems are those of ``piazzi.benchmark`` (``bal.*``), from their one start, BAL's initial guess, in two tiers:
``PROBLEMS``, the subset of the slow test (a few minutes in all), and ``LARGE_PROBLEMS``, the very slow tier (about ten
minutes per run: :func:`piazzi.schur_solver` makes ``V^-1 W^T`` dense, which costs points times cameras).

Every solver is a method of :func:`piazzi.least_squares_system` on the problem's sparse normal equations, on its
manifold, with the Schur complement (:func:`piazzi.schur_solver`), as in ``notebooks/bundle_adjustment.ipynb``.
A bundle adjustment has no certified optimum: a run is scored by the correct digits of its final cost against the
lowest cost known, ``metadata["best_known_cost"]`` (:func:`cost_digits`), and is *solved* at ``SOLVED`` digits, as
Ceres Solver counts the Moré-Garbow-Hillstrom problems.

The baseline, ``tests/bal_baseline.json``, holds for every run (solver, problem, start) the correct digits, whether the
solver reported convergence, and the evaluations used, in the format of the MGH and NIST baselines. Regenerate it with
``uv run python scripts/bal_baseline.py`` (``--large`` for the very slow tier) and review the diff. Every run is slow
or very slow (see ``test_bal_benchmark.py``).
"""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Callable
from pathlib import Path

import torch

import piazzi
import piazzi.benchmark

BASELINE = Path(__file__).with_name("bal_baseline.json")
# The subset of the slow test: a few thousand to twenty thousand points, each run under a minute.
PROBLEMS = ["bal.ladybug_49", "bal.ladybug_73", "bal.trafalgar_21", "bal.trafalgar_50", "bal.dubrovnik_16"]
# The very slow tier: the other BAL problems of piazzi.benchmark.
LARGE_PROBLEMS = [p for p in piazzi.benchmark.list_problems("bal") if p not in PROBLEMS]
STARTS = (0,)
SOLVED = 4.0  # correct digits of the cost at which a run counts as solved, as for the MGH benchmark
MAX_DIGITS = 12.0  # a run at or below the best known cost has this many digits
MAX_ITER = 100


def cost_digits(problem: piazzi.benchmark.BenchmarkProblem, cost: float) -> float:
    """The correct digits of ``cost`` against the best known cost of ``problem``, as Ceres Solver counts them.

    That is :meth:`piazzi.benchmark.BenchmarkProblem.log_relative_error` with ``best_known_cost`` in place of the
    optimum, except that a cost at or below the best known one has ``MAX_DIGITS``: it is a better local minimum, not a
    wrong answer (``scripts/bal_baseline.py`` reports it, so that the best known cost can be updated).
    """
    if not math.isfinite(cost):
        return 0.0
    best = problem.metadata["best_known_cost"]
    excess = (cost - best) / best
    return MAX_DIGITS if excess <= 0 else min(max(-math.log10(excess), 0.0), MAX_DIGITS)


def _system(
    method: str, **settings
) -> Callable[[piazzi.benchmark.BenchmarkProblem, torch.Tensor], piazzi.OptimizeResult]:
    def run(problem, x0):
        assert problem.blocks is not None  # every BAL problem has its residual blocks
        schur = piazzi.schur_solver(n_eliminate=3 * problem.metadata["n_points"], block_size=3)
        return piazzi.least_squares_system(
            problem.blocks.system,
            x0,
            method=method,
            manifold=problem.blocks.manifold,
            value_fun=problem.blocks.value,
            max_iter=MAX_ITER,
            linear_solver=schur,
            **settings,
        )

    return run


# The solvers of the benchmark: name -> run(problem, x0) with the settings used for every problem. The generic
# minimisers are left out: they take a flat vector, not a manifold, and would leave SE(3); so is trf, which has no
# manifold. lm and gn cap the step as in the notebook; dogleg has its own trust region.
SOLVERS = {
    "lm": _system("lm", damping="marquardt", max_step=1e3),
    "gn": _system("gn", max_step=1e3),
    "dogleg": _system("dogleg"),
}


def run(solver: str, problem: str, start: int) -> dict:
    """Solve ``problem`` from start ``start`` (0, its only one) with ``solver``.

    The baseline entry, with the final cost as ``"cost"``, for ``scripts/bal_baseline.py`` to compare with the best
    known cost (it is not written to the baseline).
    """
    pb = piazzi.benchmark.get_problem(problem, dtype=torch.float64)
    with warnings.catch_warnings():
        # Solvers may warn about the cases they cannot solve (a singular system, an overflow): the score is the result.
        warnings.simplefilter("ignore")
        result = SOLVERS[solver](pb, pb.starts[start].clone())
    evals = result.n_fun_grad + result.n_fun + result.n_system
    # Rounded down, so that a run just below the threshold (3.96 digits) is unsolved here too.
    cost = result.fun.item()
    lre = cost_digits(pb, cost)
    return {"lre": math.floor(lre * 10) / 10, "converged": bool(result.converged), "evals": evals, "cost": cost}


def key(solver: str, problem: str, start: int) -> str:
    """The baseline key of a run; ``start`` is 0."""
    return f"{solver}|{problem}|{start + 1}"


def all_keys(problems: list[str] | None = None) -> list[str]:
    """The baseline keys of the runs on ``problems``: both tiers by default."""
    problems = [*PROBLEMS, *LARGE_PROBLEMS] if problems is None else problems
    return [key(s, p, st) for s in SOLVERS for p in problems for st in STARTS]


def is_large(run_key: str) -> bool:
    """Whether a run is in the very slow tier."""
    return run_key.split("|")[1] in LARGE_PROBLEMS


def read_baseline() -> dict[str, dict]:
    return json.loads(BASELINE.read_text())["runs"] if BASELINE.exists() else {}


def write_baseline(runs: dict[str, dict]) -> None:
    # One run per line keeps the diff of a regenerated baseline readable.
    entries = {k: {f: v for f, v in entry.items() if f != "cost"} for k, entry in runs.items()}
    lines = [f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in sorted(entries.items())]
    BASELINE.write_text('{\n "runs": {\n' + ",\n".join(lines) + "\n }\n}\n")
