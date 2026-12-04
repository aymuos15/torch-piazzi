"""Render benchmark JSON as an interactive HTML report without optional dependencies.

The page is built in the browser by ``_assets/report.js`` (filters, the solver-by-problem matrix, performance and data
profiles, sortable tables), from the compact data that :func:`report_data` embeds. The standalone report inlines the
script and its stylesheet; the documentation's Benchmarks page loads them as static files (``docs/conf.py``).
"""

from __future__ import annotations

import json
from collections import defaultdict
from html import escape
from importlib.resources import files
from typing import Any

from ._runner import SCHEMA_VERSION

EVAL_FIELDS = ("n_fun_grad", "n_fun", "n_system")
ASSETS = files("piazzi.benchmark").joinpath("_assets")


def _case_key(row):
    return row["problem"], json.dumps(row["parameters"], sort_keys=True), row["start"]


def _problem_labels(rows):
    """Name each problem variant: the problem, plus the parameters that differ between its variants in the report.

    Gay's bounded variant of an MGH problem is ``mgh.pb4:bounded``, as the regression test names it.
    """
    variants = defaultdict(dict)
    for row in rows:
        variants[row["problem"]][_case_key(row)[1]] = row["parameters"]
    labels = {}
    for name, by_key in variants.items():
        differ = [
            k for k in {k for p in by_key.values() for k in p} if len({repr(p.get(k)) for p in by_key.values()}) > 1
        ]
        for key, parameters in by_key.items():
            label = name
            for k in sorted(differ):
                if k == "bounded":
                    label += ":bounded" if parameters.get(k) else ""
                else:
                    label += f" {k}={parameters.get(k)}"
            labels[name, key] = label
    return labels


def _validate(report: Any) -> None:
    if not isinstance(report, dict) or report.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported benchmark report schema")
    rows, run = report.get("runs"), report.get("run")
    if not isinstance(rows, list) or not isinstance(run, dict) or not isinstance(run.get("runner"), str):
        raise ValueError("malformed benchmark report: expected run metadata and rows")
    required = {"problem", "solver", "parameters", "start", "status", "solved", "nvar", *EVAL_FIELDS}
    if any(not isinstance(row, dict) or not required.issubset(row) for row in rows):
        raise ValueError("malformed benchmark report: incomplete run row")


def report_data(report: Any) -> dict[str, Any]:
    """The data that ``report.js`` draws: solvers and problem variants by index, and one short record per run.

    A problem variant has a label (``mgh.pb4:bounded``), a group for the problem filter (its family, such as ``mgh``
    or ``nist``, and ``mgh:bounded`` for Gay's bounded variants) and its number of variables. A run has the indices of
    its problem and solver, its start, status, ``solved``, ``converged``, objective, digits, the three evaluation
    counts (``fg``, ``f``, ``sys``), the cost of one system evaluation ``sw`` (see ``_runner.system_cost``), its
    elapsed time ``t`` in seconds and its message.
    """
    _validate(report)
    rows = report["runs"]
    labels = _problem_labels(rows)
    solvers: dict[str, int] = {}
    problems: dict[tuple[str, str], int] = {}
    problem_list: list[dict[str, Any]] = []
    runs = []
    for row in rows:
        s = solvers.setdefault(row["solver"], len(solvers))
        key = _case_key(row)[:2]
        if key not in problems:
            problems[key] = len(problem_list)
            family = row["problem"].split(".", 1)[0]
            problem_list.append(
                {
                    "label": labels[key],
                    "group": family + (":bounded" if row["parameters"].get("bounded") else ""),
                    "nvar": row["nvar"],
                }
            )
        runs.append(
            {
                "p": problems[key],
                "s": s,
                "start": row["start"],
                "status": row["status"],
                "solved": bool(row["solved"]),
                "converged": bool(row.get("converged", False)),
                "objective": row.get("objective"),
                "digits": row.get("digits"),
                "fg": row["n_fun_grad"],
                "f": row["n_fun"],
                "sys": row["n_system"],
                "sw": row.get("system_cost"),  # None in a report from before it was recorded: 1 + n is assumed
                "t": row.get("elapsed_time"),
                "message": row.get("message") or "",
            }
        )
    return {"runner": report["run"]["runner"], "solvers": list(solvers), "problems": problem_list, "runs": runs}


def _run_summary(run: dict) -> str:
    """Say where and how the runs were made: the counts depend on the platform's rounding."""
    system, software = run.get("system") or {}, run.get("software") or {}
    piazzi = run.get("piazzi") or {}
    facts = [
        f"piazzi {piazzi['version']}" if piazzi.get("version") else None,
        f"PyTorch {software['torch']}" if software.get("torch") else None,
        system.get("cpu"),
        system.get("os"),
        " ".join(str(run[k]) for k in ("device", "dtype") if run.get(k)) or None,
    ]
    text = "Run with " + ", ".join(escape(str(fact)) for fact in facts if fact) + "." if any(facts) else ""
    if run.get("command"):
        text += f" Command: <code>{escape(run['command'])}</code>."
    text += (
        " Another platform can stop some runs at another point or after another number of evaluations: rounding"
        " differs from one CPU, library or PyTorch build to another."
    )
    return f"<p>{text.strip()}</p>"


def _script_json(value: Any) -> str:
    """JSON that is safe inside a ``<script>`` element: no ``</script>`` or comment opener can end it early."""
    return json.dumps(value, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")


def render_report(report: Any, *, themed: bool = False) -> str:
    """Render the content of a schema-version-1 report: how it was run, and the element that ``report.js`` fills.

    ``themed`` is for the documentation, whose page gives each report an ``<h2>``: the report's headings are then one
    level lower.
    """
    data = report_data(report)
    heading = "h3" if themed else "h2"
    return (
        _run_summary(report["run"])
        + f'<div class="pz-report" data-heading="{heading}">'
        + f'<script type="application/json">{_script_json(data)}</script>'
        + "<noscript><p>The report is drawn by JavaScript: enable it to see the runs and the profiles.</p></noscript>"
        + "</div>"
    )


def render_html(report: Any) -> str:
    """Render a standalone report, with the script and stylesheet inlined so that it works offline."""
    body = render_report(report)
    title = f"piazzi benchmark — {escape(report['run']['runner'])}"
    css = ASSETS.joinpath("report.css").read_text(encoding="utf-8")
    script = ASSETS.joinpath("report.js").read_text(encoding="utf-8")
    if "</" in script:  # it would close the <script> element that the script is inlined in
        raise RuntimeError("report.js contains '</', which would end its inlined <script> element early")
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{title}</title>"
        "<style>body{font:16px/1.5 system-ui,-apple-system,'Segoe UI',sans-serif;margin:2rem;"
        "background:#fff}@media (prefers-color-scheme: dark){body{background:#131416;color:#efefef}}"
        f"code{{font-size:.9em}}</style><style>{css}</style>"
        f"<h1>{title}</h1>\n{body}\n<script>{script}</script></html>"
    )
