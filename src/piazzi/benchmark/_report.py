"""Render benchmark JSON as standalone HTML without optional dependencies."""

from __future__ import annotations

import json
from collections import defaultdict
from html import escape
from typing import Any

from ._runner import SCHEMA_VERSION

EVAL_FIELDS = ("n_fun_grad", "n_fun", "n_system")


def _profiles(rows, field):
    """Compute per-solver performance ratios and costs per simplex gradient."""
    cases = defaultdict(dict)
    for row in rows:
        key = (row["problem"], json.dumps(row["parameters"], sort_keys=True), row["start"])
        cases[key][row["solver"]] = row
    solvers = sorted({row["solver"] for row in rows if row["status"] != "unsupported"})
    ratios = {solver: [] for solver in solvers}
    costs = {solver: [] for solver in solvers}
    comparable = 0
    for case in cases.values():
        if not solvers or any(solver not in case or case[solver]["status"] == "unsupported" for solver in solvers):
            continue
        counts = {
            solver: case[solver][field] for solver in solvers if case[solver]["solved"] and case[solver][field] > 0
        }
        if not counts:
            continue  # this evaluation kind did not solve this case
        comparable += 1
        best = min(counts.values())
        for solver, count in counts.items():
            ratios[solver].append(count / best)
            costs[solver].append(count / (case[solver]["nvar"] + 1))
    return comparable, ratios, costs


def _table(headers, rows):
    heading = "".join(f"<th>{escape(str(value))}</th>" for value in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(value)) if value is not None else '—'}</td>" for value in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{heading}</tr></thead><tbody>{body}</tbody></table>"


def _profile_table(series, n):
    if not n:
        return "<p>No comparable solved cases with this evaluation kind.</p>"
    thresholds = sorted({value for values in series.values() for value in values})
    return _table(
        ["Budget", *series],
        (
            [f"{budget:.4g}", *(f"{sum(value <= budget for value in values) / n:.1%}" for values in series.values())]
            for budget in thresholds
        ),
    )


def render_html(report: Any) -> str:
    """Render run rows and per-count performance/data profiles for schema version 1."""
    if not isinstance(report, dict) or report.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported benchmark report schema")
    rows, run = report.get("runs"), report.get("run")
    if not isinstance(rows, list) or not isinstance(run, dict) or not isinstance(run.get("runner"), str):
        raise ValueError("malformed benchmark report: expected run metadata and rows")
    required = {"problem", "solver", "parameters", "start", "status", "solved", "nvar", *EVAL_FIELDS}
    if any(not isinstance(row, dict) or not required.issubset(row) for row in rows):
        raise ValueError("malformed benchmark report: incomplete run row")
    title = f"piazzi benchmark — {escape(run['runner'])}"
    columns = ["problem", "solver", "start", "status", "objective", "digits", *EVAL_FIELDS, "elapsed_time", "message"]
    sections = [
        '<!doctype html><html lang="en"><meta charset="utf-8">',
        f"<title>{title}</title>",
        "<style>body{font:16px system-ui;margin:2rem}table{border-collapse:collapse}"
        "th,td{padding:.35rem;border:1px solid #999}th{background:#eee}summary{cursor:pointer}</style>",
        f"<h1>{title}</h1>",
        _table(columns, ([row.get(column) for column in columns] for row in rows)),
        "<h2>Evaluation profiles</h2><p>Each column shows the fraction of comparable cases solved under the budget. "
        "Ratios use the best positive count for each case; data budgets use the count divided by n + 1.</p>",
    ]
    for field in EVAL_FIELDS:
        n, ratios, costs = _profiles(rows, field)
        sections.extend(
            [
                f"<details><summary>{field} ({n} cases)</summary>",
                "<h3>Performance profile</h3>",
                _profile_table(ratios, n),
                "<h3>Data profile</h3>",
                _profile_table(costs, n),
                "</details>",
            ]
        )
    return "\n".join([*sections, "</html>"])
