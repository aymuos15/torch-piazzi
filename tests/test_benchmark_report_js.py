"""The computations of the interactive benchmark report (``report.js``), tested with node's own test runner.

The report's script draws the matrix and the profiles in the browser; its pure functions (performance ratios, data
profile budgets, the shades of the matrix, sorting and filtering) are tested in ``tests/js/report.test.mjs``. This file
runs those tests, and skips when node is not installed.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

NODE = shutil.which("node")


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_report_script_computations():
    assert NODE is not None
    tests = Path(__file__).with_name("js") / "report.test.mjs"
    result = subprocess.run([NODE, "--test", str(tests)], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
