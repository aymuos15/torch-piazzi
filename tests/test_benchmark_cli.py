"""Command-line benchmark runs use the registry and report actual solver counts."""

import json

import pytest

import piazzi
from piazzi.benchmark import _runner, get_problem
from piazzi.benchmark._cli import main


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

    monkeypatch.setattr(_runner, "_solve", fail)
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
