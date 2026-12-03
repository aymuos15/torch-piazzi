"""The Moré-Garbow-Hillstrom benchmark of the regression test: piazzi's solvers on the 35 problems from three starts.

The problems are those of ``piazzi.benchmark`` (``mgh.pb1`` to ``mgh.pb35``, at their default sizes) and the starts are
the first three of each: ``x0``, ``10 x0`` and ``100 x0``. A run is scored as Ceres Solver scores it, by the correct
digits of the final cost (:meth:`piazzi.benchmark.BenchmarkProblem.log_relative_error`), and is *solved* at
``SOLVED`` digits.

The baseline, ``tests/mgh_baseline.json``, holds for every run (solver, problem, start) the correct digits, whether the
solver reported convergence, and the evaluations used; a run that raised a ``LinAlgError`` has its name as ``error``.
Regenerate it with ``uv run python scripts/mgh_baseline.py`` and review the diff.
The default (fast) test runs the runs that the baseline lists as solved with a margin, by the ``DEFAULT_SOLVERS``;
everything else runs only in slow mode (see ``test_mgh_benchmark.py``).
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

BASELINE = Path(__file__).with_name("mgh_baseline.json")
PROBLEMS = [f"mgh.pb{k}" for k in range(1, 36)]
STARTS = (0, 1, 2)
SOLVED = 4.0  # correct digits of the cost at which Ceres counts a problem as solved
MARGIN = 5.0  # a run is in the default test only if it has this many digits, so that rounding on another platform
# cannot take it below SOLVED
MAX_DIGITS = 12.0  # the digits of a run that reaches an optimum of zero are capped here: 1e-30 and 1e-25 are the same


def _least_squares(method: str) -> Callable[[piazzi.benchmark.BenchmarkProblem, torch.Tensor], piazzi.OptimizeResult]:
    def run(problem, x0):
        return piazzi.least_squares(problem.fun, x0, method=method, max_iter=1000)

    return run


def _half_square(problem):
    return lambda x: 0.5 * problem.fun(x).square().sum()


# The solvers of the benchmark: name -> run(problem, x0) with the settings used for every problem.
SOLVERS = {
    "trf": _least_squares("trf"),
    "lm": _least_squares("lm"),
    "gn": _least_squares("gn"),
    "dogleg": _least_squares("dogleg"),
    "lbfgs": lambda problem, x0: piazzi.lbfgs(_half_square(problem), x0, line_search="strong_wolfe", max_iter=5000),
    "bfgs": lambda problem, x0: piazzi.bfgs(_half_square(problem), x0, max_iter=5000),
    "hzcg": lambda problem, x0: piazzi.hzcg(_half_square(problem), x0, max_iter=5000),
}
DEFAULT_SOLVERS = ("trf", "lm", "lbfgs")  # the solvers whose solved runs are in the fast test

# Runs whose result depends on rounding: another platform's last bits send them to another end, or to the same end in
# another number of evaluations. They are out of the fast test, and a failure in the slow test is an xfail, not a
# regression. Found by comparing the macOS baseline with CI's Linux runners and with a Linux x86-64 run (PR 103):
PLATFORM_SENSITIVE = {
    "lbfgs|mgh.pb12|2",  # Box three-dimensional from 10 x0: 12 digits on macOS, 1.8 on Linux
    "gn|mgh.pb35|3",  # Chebyquad from 100 x0: 12 digits on both, but 136 evaluations on macOS and 286 on Linux
    "lm|mgh.pb2|1",  # Freudenstein and Roth stops at its other minimum; only Linux reports converged=True there
}


def run(solver: str, problem: str, start: int) -> dict:
    """Solve ``problem`` from start ``start`` (0, 1 or 2) with ``solver``."""
    pb = piazzi.benchmark.get_problem(problem, dtype=torch.float64)
    with warnings.catch_warnings():
        # Solvers may warn about the cases they cannot solve (a singular system, an overflow): the score is the result.
        warnings.simplefilter("ignore")
        try:
            result = SOLVERS[solver](pb, pb.starts[start].clone())
        except torch.linalg.LinAlgError as err:  # singular normal equations of lm (issue 97); any other error is a bug
            return {"lre": 0.0, "converged": False, "evals": 0, "error": type(err).__name__}
    cost = result.fun.item()
    lre = min(pb.log_relative_error(cost), MAX_DIGITS) if math.isfinite(cost) else 0.0
    evals = result.n_fun_grad + result.n_fun + result.n_system
    # Rounded down, so that a run just below the threshold (3.96 digits) is unsolved here too.
    return {"lre": math.floor(max(lre, 0.0) * 10) / 10, "converged": bool(result.converged), "evals": evals}


def key(solver: str, problem: str, start: int) -> str:
    """The baseline key of a run; ``start`` is 0, 1 or 2."""
    return f"{solver}|{problem}|{start + 1}"


def all_keys() -> list[str]:
    return [key(s, p, st) for s in SOLVERS for p in PROBLEMS for st in STARTS]


def in_default_run(run_key: str, entry: dict) -> bool:
    """Whether the fast test runs this baseline entry."""
    return run_key.split("|")[0] in DEFAULT_SOLVERS and entry["lre"] >= MARGIN and run_key not in PLATFORM_SENSITIVE


def read_baseline() -> dict[str, dict]:
    return json.loads(BASELINE.read_text())["runs"] if BASELINE.exists() else {}


def write_baseline(runs: dict[str, dict]) -> None:
    # One run per line keeps the diff of a regenerated baseline readable.
    lines = [f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in sorted(runs.items())]
    BASELINE.write_text('{\n "runs": {\n' + ",\n".join(lines) + "\n }\n}\n")
