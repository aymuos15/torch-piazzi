"""Render benchmark JSON as standalone HTML without optional dependencies."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from html import escape
from typing import Any

from ._runner import SCHEMA_VERSION

EVAL_FIELDS = ("n_fun_grad", "n_fun", "n_system")


def _comparable_groups(rows):
    """Group cases by the solvers that support them."""
    cases = defaultdict(dict)
    for row in rows:
        key = (row["problem"], json.dumps(row["parameters"], sort_keys=True), row["start"])
        cases[key][row["solver"]] = row
    groups = defaultdict(list)
    for case in cases.values():
        supported = tuple(sorted(solver for solver, row in case.items() if row["status"] != "unsupported"))
        if supported:
            groups[supported].append(case)
    return groups


def _profiles(cases, solvers, field):
    """Compute performance ratios and costs per simplex gradient on one comparable set."""
    ratios = {solver: [] for solver in solvers}
    costs = {solver: [] for solver in solvers}
    comparable = 0
    for case in cases:
        if not any(case[solver][field] > 0 for solver in solvers):
            continue
        comparable += 1
        counts = {
            solver: case[solver][field] for solver in solvers if case[solver]["solved"] and case[solver][field] > 0
        }
        if not counts:
            continue
        best = min(counts.values())
        for solver, count in counts.items():
            ratios[solver].append(count / best)
            costs[solver].append(count / (case[solver]["nvar"] + 1))
    return comparable, ratios, costs


def _table(headers, rows, *, details=False):
    heading = "".join(f"<th>{escape(str(value))}</th>" for value in headers)
    body = []
    for row in rows:
        cells = [escape(str(value)) if value is not None else "—" for value in row]
        if details:
            message = cells.pop()
            cells[3] = f'<span title="{message}">{cells[3]}</span>'
        body.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>")
    return f"<table><thead><tr>{heading}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def _profile_table(series, n):
    values = [value for values in series.values() for value in values]
    if not values:
        return "<p>No solved cases with this evaluation kind.</p>"
    # A grid of powers of two from the smallest to the largest value: one row per distinct value would make a table
    # of hundreds of rows for a full sweep.
    thresholds = [2.0**k for k in range(math.floor(math.log2(min(values))), math.ceil(math.log2(max(values))) + 1)]
    return _table(
        ["Budget", *series],
        (
            [f"{budget:.4g}", *(f"{sum(value <= budget for value in values) / n:.1%}" for values in series.values())]
            for budget in thresholds
        ),
    )


def _profile_plot(series, n):
    positive = [value for values in series.values() for value in values]
    if not positive:
        return ""
    lo = math.floor(math.log2(min(positive)))
    hi = max(lo + 1, math.ceil(math.log2(max(positive))))
    left, right, top, bottom = 56, 570, 16, 176
    paths = []
    legend = []
    for index, (solver, values) in enumerate(series.items()):
        colour = f"hsl({index * 137.5 % 360:.1f} 65% 48%)"
        path = [f"M {left} {bottom}"]
        for rank, value in enumerate(sorted(values), 1):
            x = left + (right - left) * (math.log2(value) - lo) / (hi - lo)
            y = bottom - (bottom - top) * rank / n
            path.append(f"H {x:.2f} V {y:.2f}")
        path.append(f"H {right}")
        paths.append(f'<path d="{" ".join(path)}" stroke="{colour}" stroke-width="2.5" fill="none"/>')
        legend.append(f'<li><span style="color:{colour}">■</span> {escape(solver)}</li>')
    return (
        '<figure><svg viewBox="0 0 600 220" role="img" aria-label="Fraction of cases solved by evaluation budget"'
        ' style="width:100%;max-width:600px;color:inherit">'
        f'<path d="M {left} {top} V {bottom} H {right}" fill="none" stroke="currentColor"/>'
        f'{"".join(paths)}<g fill="currentColor" font-size="14">'
        f'<text x="8" y="{top + 5}">100%</text><text x="25" y="{bottom}">0%</text>'
        f'<text x="{left}" y="197">{2.0**lo:.4g}</text>'
        f'<text x="{right}" y="197" text-anchor="end">{2.0**hi:.4g}</text>'
        '<text x="313" y="216" text-anchor="middle">Budget (log scale)</text>'
        f"</g></svg><figcaption><ul>{''.join(legend)}</ul></figcaption></figure>"
    )


def render_report(report: Any, *, themed: bool = False) -> str:
    """Render the content of a schema-version-1 report."""
    if not isinstance(report, dict) or report.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported benchmark report schema")
    rows, run = report.get("runs"), report.get("run")
    if not isinstance(rows, list) or not isinstance(run, dict) or not isinstance(run.get("runner"), str):
        raise ValueError("malformed benchmark report: expected run metadata and rows")
    required = {"problem", "solver", "parameters", "start", "status", "solved", "nvar", *EVAL_FIELDS}
    if any(not isinstance(row, dict) or not required.issubset(row) for row in rows):
        raise ValueError("malformed benchmark report: incomplete run row")
    columns = ["problem", "solver", "start", "status", "objective", "digits", *EVAL_FIELDS, "elapsed_time", "message"]
    if themed:
        rows = [
            {
                **row,
                **{
                    column: format(row[column], spec)
                    for column, spec in (("objective", ".4g"), ("digits", ".1f"))
                    if row.get(column) is not None
                },
            }
            for row in rows
        ]
    table = _table(
        columns[:-1] if themed else columns, ([row.get(column) for column in columns] for row in rows), details=themed
    )
    heading = "h3" if themed else "h2"
    sections = [
        f'<div class="table-wrapper">{table}</div>' if themed else table,
        f"<{heading}>Evaluation profiles</{heading}><p>"
        "Each column shows the fraction of comparable cases solved under the budget. "
        "Cases are grouped by their supported solvers. Ratios use the best positive count for each case; "
        "data budgets use the count divided by n + 1.</p>",
    ]
    groups = _comparable_groups(rows)
    for field in EVAL_FIELDS:
        profiles = [(solvers, *_profiles(groups[solvers], solvers, field)) for solvers in sorted(groups)]
        sections.append(f"<details><summary>{field} ({sum(n for _, n, _, _ in profiles)} cases)</summary>")
        if not any(n for _, n, _, _ in profiles):
            sections.append("<p>No comparable cases used this evaluation kind.</p>")
        for solvers, n, ratios, costs in profiles:
            if n:
                sections.extend(
                    [
                        f"<h3>{escape(', '.join(solvers))} ({n} cases)</h3>",
                        "<h4>Performance profile</h4>",
                        _profile_plot(ratios, n) if themed else "",
                        _profile_table(ratios, n),
                        "<h4>Data profile</h4>",
                        _profile_plot(costs, n) if themed else "",
                        _profile_table(costs, n),
                    ]
                )
        sections.append("</details>")
    return "\n".join(sections)


def render_html(report: Any) -> str:
    """Render a standalone report with run rows and evaluation profiles."""
    body = render_report(report)
    title = f"piazzi benchmark — {escape(report['run']['runner'])}"
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        f"<title>{title}</title>"
        "<style>body{font:16px system-ui;margin:2rem}table{border-collapse:collapse}"
        "th,td{padding:.35rem;border:1px solid #999}th{background:#eee}summary{cursor:pointer}</style>"
        f"<h1>{title}</h1>\n{body}\n</html>"
    )
