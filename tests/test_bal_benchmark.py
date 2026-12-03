"""Non-regression test on Bundle Adjustment in the Large, for piazzi's solvers (slow: not run by default).

Run it with ``uv run pytest -m slow tests/test_bal_benchmark.py`` (about six minutes, and the BAL files are downloaded
the first time) after a change that could alter how a solver behaves on a large sparse problem: the solvers on a
manifold, the Schur solver, :class:`piazzi.ResidualBlocks`, the stopping rules. See AGENTS.md. The runs on the large
problems are marked ``very_slow`` instead, which ``-m slow`` leaves out: ``uv run pytest -m very_slow
tests/test_bal_benchmark.py`` runs them (about 45 minutes), for a change to the Schur solver or the residual blocks
that could behave differently at scale.

By default the runs are on the CPU in float64. ``--bal-device``, ``--bal-dtype`` and ``--bal-placement`` run them
elsewhere, against the baseline of that configuration, for example on an Apple GPU in float32:
``uv run pytest -m slow tests/test_bal_benchmark.py --bal-device mps --bal-dtype float32`` (see ``Config`` in
``bal_benchmark.py``).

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

import types

import bal_benchmark as bench
import pytest

import piazzi.benchmark

DIGITS_SLACK = 1.0  # digits a solved run may lose, for platform differences in rounding
MARGIN = 5.0  # a run with more digits than this must keep this many, so that it stays solved
EVALS_SLACK = 1.25, 5  # a solved run may use this factor of its baseline evaluations, plus this many


def _config(config: pytest.Config) -> bench.Config:
    # conftest.py has checked the options
    return bench.Config(
        config.getoption("--bal-device"), config.getoption("--bal-dtype"), config.getoption("--bal-placement")
    )


def _tier(run_key: str):
    return pytest.mark.very_slow if bench.is_large(run_key) else pytest.mark.slow


def pytest_generate_tests(metafunc):
    """Every run of the benchmark, in the configuration of the ``--bal-*`` options, with the marker of its tier."""
    if "run_key" in metafunc.fixturenames:
        metafunc.parametrize("run_key", [pytest.param(k, id=k, marks=_tier(k)) for k in bench.all_keys()])


@pytest.fixture(scope="module")
def config(request) -> bench.Config:
    config = _config(request.config)
    reason = config.unavailable()
    if reason:
        pytest.skip(reason)
    return config


@pytest.fixture(scope="module")
def baseline(config) -> dict[str, dict]:
    runs = bench.read_baseline(config)
    if not runs and config != bench.DEFAULT:
        options = f"--device {config.device} --dtype {config.dtype} --placement {config.placement}"
        pytest.skip(f"no baseline for {config.name}: make one with uv run python scripts/bal_baseline.py {options}")
    return runs


def test_baseline_covers_the_benchmark(config, baseline):
    """Adding a solver or a problem needs a regenerated baseline (of the default configuration; one of another
    configuration may hold only the runs that were made)."""
    if config != bench.DEFAULT:
        pytest.skip("only the baseline of the default configuration must cover every run")
    expected = set(bench.all_keys())
    assert expected == set(baseline), (
        "tests/bal_baseline.json is out of date: run uv run python scripts/bal_baseline.py (and --large). "
        f"Missing: {sorted(expected - set(baseline))[:5]}; stale: {sorted(set(baseline) - expected)[:5]}"
    )


def test_no_regression(run_key, config, baseline, request):
    solver, problem, start = run_key.split("|")
    if run_key not in baseline:
        pytest.skip(f"{run_key} is not in {config.baseline.name}: regenerate it with scripts/bal_baseline.py")
    before = baseline[run_key]
    if run_key in bench.PLATFORM_SENSITIVE.get(config.name, ()):
        request.applymarker(pytest.mark.xfail(strict=False, reason=f"varies from run to run on {config.name}"))
    try:
        bench.load_data(problem)
    except (OSError, ValueError) as err:  # the BAL files are downloaded the first time (or are not BAL files)
        pytest.skip(f"BAL data is not available: {err}")
    after = bench.run(solver, problem, int(start) - 1, config)  # an error of the solver fails the test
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


def test_an_error_of_a_solver_is_not_a_skip(monkeypatch):
    """Only a missing BAL file skips a run: a solver that raises ValueError (schur_solver on a system that is not block
    diagonal, for example) must fail the test, not hide as "BAL data is not available"."""

    def failing_solver(*args):
        raise ValueError("the eliminated part of H is not block diagonal")

    monkeypatch.setattr(bench, "load_data", lambda problem: None)
    monkeypatch.setattr(bench, "run", failing_solver)
    try:
        with pytest.raises(ValueError, match="block diagonal"):
            test_no_regression(
                "lm|bal.ladybug_49|1", bench.DEFAULT, {"lm|bal.ladybug_49|1": {"lre": 12.0}}, request=None
            )
    except pytest.skip.Exception as skip:
        pytest.fail(f"an error of the solver was reported as a skip: {skip}")


def test_a_problem_without_a_best_known_cost_says_so():
    """A BAL problem just added, before its first long run, has no best known cost: scoring it must say what to do,
    not fail with a TypeError on None."""
    problem = types.SimpleNamespace(name="bal.new_1", metadata={"best_known_cost": None})
    with pytest.raises(ValueError, match="no best known cost: add one to BEST_KNOWN_COSTS"):
        bench.cost_digits(problem, 1.0)


def test_a_missing_best_known_cost_is_none(monkeypatch):
    """get_problem must not fail with a KeyError on a BAL problem without an entry in BEST_KNOWN_COSTS."""
    np = pytest.importorskip("numpy")  # not a required dependency: only reading a BAL file needs it
    from piazzi.benchmark import _bal

    monkeypatch.delitem(_bal.BEST_KNOWN_COSTS, "ladybug_49")
    camera = [0.01, 0.02, 0.03, 0.1, 0.2, 0.3, 500.0, 0.0, 0.0]  # BAL's 9 parameters of one camera
    data = (np.array([camera]), np.array([[0.0, 0.0, -10.0]]), np.array([0]), np.array([0]), np.array([[1.0, 2.0]]))
    monkeypatch.setattr(_bal, "read_bal_data", lambda name: data)
    assert piazzi.benchmark.get_problem("bal.ladybug_49").metadata["best_known_cost"] is None
