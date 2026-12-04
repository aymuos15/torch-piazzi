"""Command-line benchmark runs use the registry and report actual solver counts."""

import json

import pytest
import torch
from mgh_benchmark import run as run_mgh

import piazzi
from piazzi.benchmark import _cli, _runner, get_problem
from piazzi.benchmark._cli import main
from piazzi.benchmark._report import render_html, render_report


def test_smoke_report_records_native_counts_and_renders_html(tmp_path):
    output, html = tmp_path / "smoke.json", tmp_path / "smoke.html"
    args = ["run", "--smoke", "--problem", "mgh.pb1", "--solver", "lm", "--runner", "<test>"]
    assert main([*args, "--out", str(output)]) == 0
    report = json.loads(output.read_text())
    assert report["schema_version"] == 1
    (row,) = report["runs"]
    problem = get_problem("mgh.pb1", device="cpu")
    result = piazzi.least_squares(problem.fun, problem.x0, max_iter=3)
    assert row["problem"] == "scipy.rosen" and row["start"] == 0
    assert row["objective"] == result.fun.item() and row["status"] == "max_iter"
    assert (row["n_fun_grad"], row["n_fun"], row["n_system"]) == (result.n_fun_grad, result.n_fun, result.n_system)
    assert main(["report", str(output), "--html", str(html)]) == 0
    assert "&lt;test&gt;" in html.read_text()
    assert "Performance profile" in html.read_text()


def test_report_includes_bounded_variants_and_skips_incompatible_solvers(tmp_path):
    output = tmp_path / "bound.json"
    args = ["run", "--smoke", "--problem", "mgh.pb4", "--bounded", "--solver", "lm"]
    assert main([*args, "--out", str(output)]) == 0
    unbounded, bounded = json.loads(output.read_text())["runs"]
    assert not unbounded["parameters"]["bounded"]
    assert bounded["parameters"]["bounded"] and bounded["status"] == "unsupported"
    assert bounded["n_system"] == 0


def test_themed_report_has_profile_plots_and_compact_rows(tmp_path):
    output = tmp_path / "mgh.json"
    assert main(["run", "--mgh-settings", "--problem", "mgh.pb1", "--solver", "lm", "--out", str(output)]) == 0
    report = json.loads(output.read_text())
    report["runs"][0].update(objective=0.01234567, digits=5.43, message='Checked "point" <x>')
    themed = render_report(report, themed=True)
    assert themed.count("<svg") >= 2  # Performance and data plots share the report's comparable cases.
    assert "0.01235" in themed and ">5.4</td>" in themed
    assert 'title="Checked &quot;point&quot; &lt;x&gt;"' in themed
    assert "<th>message</th>" not in themed
    assert "<th>message</th>" in render_html(report)


@pytest.mark.parametrize("problem", ["bal.ladybug_49", "nist.strd.MGH09"])
def test_smoke_rejects_downloaded_problems_before_constructing_them(tmp_path, monkeypatch, capsys, problem):
    def fail(*args, **kwargs):
        pytest.fail("smoke constructed a downloaded benchmark problem")

    monkeypatch.setattr("piazzi.benchmark._cli.get_problem", fail)
    with pytest.raises(SystemExit) as exc:
        main(["run", "--smoke", "--problem", problem, "--out", str(tmp_path / "report.json")])
    assert exc.value.code == 2
    assert "downloaded data" in capsys.readouterr().err


def test_runner_reports_solver_exceptions(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("solver failed")

    monkeypatch.setattr(_runner, "solve", fail)
    row = _runner.run_case(get_problem("mgh.pb1"), 0, "lm", 3)
    assert row["status"] == "exception"
    assert row["message"] == "RuntimeError: solver failed"
    assert row["objective"] is None and row["elapsed_time"] >= 0


def test_report_rejects_unknown_schema(tmp_path, capsys):
    input_path = tmp_path / "unknown.json"
    input_path.write_text('{"schema_version": 999, "runs": []}')
    with pytest.raises(SystemExit) as exc:
        main(["report", str(input_path), "--html", str(tmp_path / "report.html")])
    assert exc.value.code == 2
    assert "unsupported benchmark report schema" in capsys.readouterr().err


def test_cli_uses_shared_nist_options_and_records_the_budget(tmp_path):
    output = tmp_path / "nist.json"
    assert (
        main(["run", "--smoke", "--nist-settings", "--problem", "mgh.pb1", "--solver", "lm qr", "--out", str(output)])
        == 0
    )
    (row,) = json.loads(output.read_text())["runs"]
    residual, _ = _runner.nist_solvers()
    solver, budget = residual["lm qr"]
    assert budget == 2000
    result = _runner.solve_nist(get_problem("mgh.pb1"), 0, "lm qr", solver, 3)
    assert row["settings"]["max_step"] == "inf"
    assert row["settings"]["budget"] == 3
    assert row["objective"] == result.fun.item() and row["n_system"] == result.n_system


@pytest.mark.parametrize(
    ("solver", "budget", "line_search"), [("lm", 1000, None), ("lbfgs", 5000, "strong_wolfe"), ("hzcg", 5000, None)]
)
def test_cli_uses_mgh_regression_settings(tmp_path, solver, budget, line_search):
    output = tmp_path / "mgh.json"
    args = ["run", "--mgh-settings", "--problem", "mgh.pb1", "--start", "0", "--solver", solver]
    assert main([*args, "--out", str(output)]) == 0
    report = json.loads(output.read_text())
    assert report["run"]["mgh_settings"]
    (row,) = report["runs"]
    assert row["settings"]["budget"] == budget
    assert row["settings"].get("line_search") == line_search
    expected = run_mgh(solver, "mgh.pb1", 0)
    assert row["solved"] and expected["lre"] >= 4
    assert row["status"] == "converged" and expected["converged"]  # the solver's own flag, named as such
    assert row["converged"] == expected["converged"]
    assert row["n_fun_grad"] + row["n_fun"] + row["n_system"] == expected["evals"]


def test_torchmin_adapter_passes_the_budget_as_an_option():
    pytest.importorskip("torchmin")
    row = _runner.run_case(get_problem("mgh.pb1"), 0, "torchmin-l-bfgs", 3)
    assert row["status"] != "exception", row["message"]
    assert 0 < row["iter"] <= 3


@pytest.mark.parametrize("solver", ["scipy-l-bfgs-b", "scipy-nelder-mead"])
def test_scipy_minimize_receives_bounds_in_per_coordinate_order(solver):
    pytest.importorskip("scipy")
    problem = get_problem("mgh.pb4", bounded=True)
    row = _runner.run_case(problem, 0, solver, 4)
    assert row["status"] != "exception", row["message"]
    assert row["objective"] is not None


def test_profiles_keep_cases_with_different_solver_capabilities():
    def row(problem, solver, status, solved=False, count=0):
        return {
            "problem": problem,
            "solver": solver,
            "parameters": {},
            "start": 0,
            "status": status,
            "solved": solved,
            "nvar": 2,
            "n_fun_grad": 0,
            "n_fun": 0,
            "n_system": count,
        }

    report = {
        "schema_version": 1,
        "run": {"runner": "test"},
        "runs": [
            row("mgh.first", "lm", "converged", True, 2),
            row("mgh.first", "schur", "unsupported"),
            row("mgh.second", "lm", "max_iter", False, 3),
            row("mgh.second", "schur", "unsupported"),
            row("bal.first", "lm", "unsupported"),
            row("bal.first", "schur", "converged", True, 4),
        ],
    }
    html = render_html(report)
    assert "n_system (3 cases)" in html
    assert "lm (2 cases)" in html and "schur (1 cases)" in html
    assert "50.0%" in html and "100.0%" in html


def test_git_info_is_only_recorded_for_a_piazzi_checkout(tmp_path):
    """A package inside someone else's repository (a virtual environment in a project) is not a piazzi checkout."""
    import shutil
    import subprocess

    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    package = tmp_path / "venv" / "src" / "piazzi" / "benchmark"
    package.mkdir(parents=True)
    assert _cli._git_info(package) == (None, None)


def test_a_problem_that_cannot_be_built_does_not_lose_the_other_reports(tmp_path, monkeypatch, capsys):
    real = _cli.get_problem

    def flaky(name, **kwargs):
        if name == "mgh.pb4":
            raise OSError("download failed")
        return real(name, **kwargs)

    monkeypatch.setattr(_cli, "get_problem", flaky)
    output = tmp_path / "partial.json"
    args = ["run", "--smoke", "--problem", "mgh.pb1", "--problem", "mgh.pb4", "--solver", "lm", "--out", str(output)]
    assert main(args) == 1
    report = json.loads(output.read_text())
    assert [row["problem"] for row in report["runs"]] == ["scipy.rosen"]
    assert report["failures"][0]["problem"] == "mgh.pb4" and "download failed" in report["failures"][0]["message"]
    assert "download failed" in capsys.readouterr().err


def test_an_out_of_range_start_is_reported_for_the_problem_and_the_sweep_goes_on(tmp_path):
    output = tmp_path / "start.json"
    assert (
        main(["run", "--smoke", "--problem", "mgh.pb1", "--solver", "lm", "--start", "99", "--out", str(output)]) == 1
    )
    report = json.loads(output.read_text())
    assert report["runs"] == [] and "no start at index 99" in report["failures"][0]["message"]


def test_without_a_known_optimum_solved_is_scored_against_the_best_run(tmp_path):
    """A solver that claims convergence at a worse point than another's is not solved (scipy.bvp has no optimum)."""
    output = tmp_path / "bvp.json"
    assert (
        main(
            [
                "run",
                "--problem",
                "scipy.bvp",
                "--solver",
                "lm",
                "--solver",
                "gn",
                "--max-iter",
                "1",
                "--out",
                str(output),
            ]
        )
        == 0
    )
    report = json.loads(output.read_text())
    (problem,) = report["problems"]
    rows = report["runs"]
    costs = [row["objective"] for row in rows if row["objective"] is not None]
    assert problem["optimal_cost"] is None and problem["best_observed_cost"] == min(costs)
    for row in rows:
        if row["objective"] is not None:
            assert row["solved"] == (row["objective"] <= problem["best_observed_cost"] * (1 + 1e-4))


@pytest.mark.parametrize("name", ["scipy.rosen", "mgh.pb1"])
def test_the_default_starts_are_the_first_three_whatever_the_name(tmp_path, name):
    """The same problem under its two names has the same starts (it has five, the first three are the paper's)."""
    output = tmp_path / "starts.json"
    assert main(["run", "--problem", name, "--solver", "lm", "--max-iter", "2", "--out", str(output)]) == 0
    assert [row["start"] for row in json.loads(output.read_text())["runs"]] == [0, 1, 2]


def test_a_budget_stop_of_a_wrapper_is_a_max_iter_status():
    pytest.importorskip("scipy")
    row = _runner.run_case(get_problem("mgh.pb1"), 0, "scipy-ls-trf", 2)
    assert row["status"] == "max_iter", row


def test_profile_tables_use_a_grid_and_not_one_row_per_value():
    def row(k, solver, count):
        return {
            "problem": f"mgh.p{k}",
            "solver": solver,
            "parameters": {},
            "start": 0,
            "status": "converged",
            "solved": True,
            "nvar": 2,
            "n_fun_grad": 0,
            "n_fun": 0,
            "n_system": count,
        }

    # 40 cases where gn needs 10 + 7k evaluations against lm's 10: 40 different ratios
    rows = [r for k in range(40) for r in (row(k, "lm", 10), row(k, "gn", 10 + 7 * k))]
    html = render_html({"schema_version": 1, "run": {"runner": "t"}, "runs": rows})
    profile = html[html.index("Performance profile") : html.index("Data profile")]
    assert profile.count("<tr>") <= 10  # the header and the powers of two from 1 to 32
    assert "100.0%" in profile  # the last row of the grid covers the largest ratio


def test_schur_variants_are_told_apart_by_their_field_and_not_by_their_name():
    assert _runner.SOLVERS["lm-schur"].schur == "direct"
    assert _runner.SOLVERS["lm-iterative-schur"].schur == "iterative"


def _profile_row(problem, solver, solved, n_fun_grad=0, n_system=0, parameters=None):
    return {
        "problem": problem,
        "solver": solver,
        "parameters": parameters or {},
        "start": 0,
        "status": "converged" if solved else "max_iter",
        "solved": solved,
        "nvar": 2,
        "n_fun_grad": n_fun_grad,
        "n_fun": 0,
        "n_system": n_system,
    }


def test_a_profile_of_an_evaluation_kind_leaves_out_the_solvers_that_do_not_count_it():
    # lm counts no n_fun_grad and lbfgs no n_system: neither must appear as a solver that solves nothing.
    rows = [
        _profile_row("p", "lm", True, n_system=5),
        _profile_row("p", "lbfgs", True, n_fun_grad=20),
    ]
    html = render_html({"schema_version": 1, "run": {"runner": "t"}, "runs": rows})
    grad = html[html.index("n_fun_grad (") : html.index("n_fun (")]
    system = html[html.index("n_system (") :]
    assert "<h3>lbfgs (1 cases)</h3>" in grad and "lm" not in grad
    assert "<h3>lm (1 cases)</h3>" in system and "lbfgs" not in system


def test_the_runs_table_tells_the_bounded_variant_apart():
    rows = [
        _profile_row("mgh.pb4", "trf", True, n_system=3, parameters={"bounded": False}),
        _profile_row("mgh.pb4", "trf", True, n_system=4, parameters={"bounded": True}),
        _profile_row("mgh.pb1", "trf", True, n_system=4, parameters={"bounded": False}),
    ]
    html = render_html({"schema_version": 1, "run": {"runner": "t"}, "runs": rows})
    assert "<td>mgh.pb4</td>" in html and "<td>mgh.pb4:bounded</td>" in html
    assert "<td>mgh.pb1</td>" in html  # a problem without variants keeps its name


def test_the_runs_table_shows_short_numbers_with_units():
    row = dict(_profile_row("p", "lm", True, n_system=5), objective=0.0, digits=300.0, elapsed_time=0.0397988479962)
    html = render_report({"schema_version": 1, "run": {"runner": "t"}, "runs": [row]}, themed=True)
    assert "elapsed (s)</th>" in html and ">0.0398</td>" in html and ">≥12</td>" in html
    assert '<td style="text-align:right">5</td>' in html


def test_the_report_records_and_shows_the_command(tmp_path):
    output = tmp_path / "r.json"
    args = ["run", "--smoke", "--problem", "mgh.pb1", "--solver", "lm", "--out", str(output)]
    assert main(args) == 0
    report = json.loads(output.read_text())
    assert report["run"]["command"].startswith("python -m piazzi.benchmark run --smoke --problem mgh.pb1")
    assert "<code>python -m piazzi.benchmark run --smoke" in render_report(report)


@pytest.mark.parametrize("solver", ["trf", "dogleg-box"])
def test_the_mgh_preset_runs_the_bounded_solvers_of_the_regression_test(tmp_path, solver):
    output = tmp_path / "mgh.json"
    assert main(["run", "--mgh-settings", "--problem", "mgh.pb4", "--start", "1", "--out", str(output)]) == 0
    runs = json.loads(output.read_text())["runs"]
    bounded = {row["solver"]: row for row in runs if row["parameters"]["bounded"]}
    assert sorted(bounded) == ["dogleg-box", "trf"]  # no lbfgs on the bounded variant, as in the regression test
    assert {row["solver"] for row in runs if not row["parameters"]["bounded"]} == set(_runner.MGH_SOLVERS)
    expected = run_mgh(solver, "mgh.pb4:bounded", 1)
    row = bounded[solver]
    assert row["converged"] == expected["converged"]
    assert row["n_fun_grad"] + row["n_fun"] + row["n_system"] == expected["evals"]


def test_backends_run_problems_on_a_manifold():
    pytest.importorskip("scipy")
    from piazzi.benchmark import BenchmarkProblem

    manifold = piazzi.SE3()
    x0 = torch.eye(4, dtype=torch.float64)
    target = manifold.plus(x0, torch.tensor([0.3, -0.2, 0.1, 0.1, 0.05, -0.15], dtype=torch.float64))
    problem = BenchmarkProblem(
        name="test.se3",
        title="SE(3) fit",
        fun=lambda T: (T - target).reshape(-1),
        starts=(x0,),
        optimal_cost=0.0,
        manifold=manifold,
    )
    row = _runner.run_case(problem, 0, "scipy-ls-trf", 100)
    assert row["status"] == "converged", row["message"]
    assert row["solved"]
