"""Checks of the Markdown sources that the Sphinx build cannot make: broken tables.

``sphinx-build -W`` accepts a table whose row has a stray ``|`` (for example ``|x|`` in a code span,
which GitHub-flavoured Markdown still reads as a cell separator): the row is silently cut or padded and
the page renders wrongly. Every row of a table must have as many cells as its header.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FILES = sorted([ROOT / "README.md", *(ROOT / "docs").rglob("*.md")])
FILES = [f for f in FILES if "_build" not in f.parts and "examples" not in f.parts]

SEPARATOR = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")


def cells(line: str) -> int:
    """Number of cells in a table row: unescaped pipes, ignoring the optional leading and trailing one."""
    body = line.strip()
    body = body[1:] if body.startswith("|") else body
    body = body[:-1] if body.endswith("|") and not body.endswith("\\|") else body
    return len(re.split(r"(?<!\\)\|", body))


def table_problems(text: str) -> list[str]:
    problems, lines, in_fence = [], text.splitlines(), False
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
        if (
            not in_fence
            and "|" in line
            and i + 1 < len(lines)
            and SEPARATOR.match(lines[i + 1])
            and "|" in lines[i + 1]
        ):
            width = cells(line)
            if cells(lines[i + 1]) != width:
                problems.append(f"line {i + 2}: separator has {cells(lines[i + 1])} cells, header {width}")
            j = i + 2
            while j < len(lines) and lines[j].strip().startswith("|"):
                if cells(lines[j]) != width:
                    problems.append(
                        f"line {j + 1}: {cells(lines[j])} cells, header has {width}: {lines[j].strip()[:70]}"
                    )
                j += 1
            i = j
            continue
        i += 1
    return problems


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_tables_are_well_formed(path):
    assert table_problems(path.read_text()) == []


def test_the_check_catches_a_stray_pipe():
    broken = "| a | b |\n|---|---|\n| `|x|` | y |\n"
    assert len(table_problems(broken)) == 1
    assert table_problems("| a | b |\n|---|---|\n| `abs(x)` | y \\| z |\n") == []
