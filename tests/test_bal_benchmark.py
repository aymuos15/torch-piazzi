"""Non-regression test on Bundle Adjustment in the Large, for piazzi's solvers (slow: not run by default).

Run it with ``uv run pytest -m slow tests/test_bal_benchmark.py`` (about six minutes, and the BAL files are downloaded
the first time) after a change that could alter how a solver behaves on a large sparse problem: the solvers on a
manifold, the Schur solver, :class:`piazzi.ResidualBlocks`, the stopping rules. See AGENTS.md. The runs on the large
problems are marked ``very_slow`` instead, which ``-m slow`` leaves out: ``uv run pytest -m very_slow
tests/test_bal_benchmark.py`` runs them (more than an hour), for a change to the Schur solver or the residual blocks
that could behave differently at scale.

Each (solver, problem, start) run is compared with ``tests/bal_baseline.json``, with the rules of the MGH and NIST
tests:

- a run that solved the problem (4 correct digits of the best known cost) must not lose more than one digit, and a run
  with more than ``MARGIN`` digits must keep ``MARGIN`` of them;
- it must not need many more evaluations (25 % and a few more): evaluations are what piazzi saves;
- a run that did not solve the problem must not newly claim ``converged=True``.

Improvements pass. After a confirmed improvement, regenerate the baseline (``uv run python scripts/bal_baseline.py``)
to keep it: see AGENTS.md.
"""

from __future__ import annotations

import bal_benchmark as bench
import pytest

BASELINE = bench.read_baseline()
DIGITS_SLACK = 1.0  # digits a solved run may lose, for platform differences in rounding
MARGIN = 5.0  # a run with more digits than this must keep this many, so that it stays solved
EVALS_SLACK = 1.25, 5  # a solved run may use this factor of its baseline evaluations, plus this many


@pytest.mark.slow
def test_baseline_covers_the_benchmark():
    """Adding a solver or a problem needs a regenerated baseline."""
    expected = set(bench.all_keys())
    assert expected == set(BASELINE), (
        "tests/bal_baseline.json is out of date: run uv run python scripts/bal_baseline.py. "
        f"Missing: {sorted(expected - set(BASELINE))[:5]}; stale: {sorted(set(BASELINE) - expected)[:5]}"
    )


RUNS = [
    pytest.param(k, id=k, marks=pytest.mark.very_slow if bench.is_large(k) else pytest.mark.slow)
    for k in sorted(BASELINE)
]


@pytest.mark.parametrize("run_key", RUNS)
def test_no_regression(run_key):
    solver, problem, start = run_key.split("|")
    before = BASELINE[run_key]
    try:
        after = bench.run(solver, problem, int(start) - 1)
    except (OSError, ValueError) as err:  # the BAL files are downloaded the first time (or are not BAL files)
        pytest.skip(f"BAL data is not available: {err}")
    if before["lre"] >= bench.SOLVED:
        assert after["lre"] >= min(before["lre"] - DIGITS_SLACK, MARGIN), (
            f"{run_key} lost digits or is no longer solved: {before} -> {after}"
        )
        factor, extra = EVALS_SLACK
        assert after["evals"] <= factor * before["evals"] + extra, (
            f"{run_key} needs more evaluations: {before} -> {after}"
        )
    else:
        known_plateau = before["converged"]  # it already claimed convergence on a wrong answer
        new_claim = after["converged"] and after["lre"] < bench.SOLVED and not known_plateau
        assert not new_claim, f"{run_key} now reports converged=True on a wrong answer: {before} -> {after}"
