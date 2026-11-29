"""Regenerate tests/nist_baseline.json, the baseline of the slow NIST benchmark test.

Usage: uv run python scripts/nist_baseline.py

Runs every piazzi solver of notebooks/nist_strd.ipynb on the 27 NIST problems from both starts (about a
minute, and the NIST data is downloaded into data/downloads/nist/ if it is not there), writes the baseline, and
prints what changed compared with the previous one. Review the changes before committing: a run that is
no longer solved (BROKEN) is a regression to explain in the commit message, and a confirmed improvement
(FIXED, more digits, fewer evaluations) is to be recorded by committing the new baseline (see AGENTS.md).
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))

from nist_benchmark import Benchmark, key, read_baseline, write_baseline


def main() -> int:
    old = read_baseline()
    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)  # the notebook runs in float64
    try:
        bench = Benchmark()
        new = {
            key(solver, problem, start): bench.run(solver, problem, start)
            for solver in bench.solvers
            for problem in bench.problems
            for start in (0, 1)
        }
    finally:
        torch.set_default_dtype(default_dtype)
    solved = bench.solved
    changes = 0
    for k in sorted(new):
        before, after = old.get(k), new[k]
        if before is None:
            if old:  # without a previous baseline, everything is new
                print(f"new       {k}: {after}")
        elif (before["lre"] >= solved) != (after["lre"] >= solved):
            print(f"{'FIXED' if after['lre'] >= solved else 'BROKEN'}     {k}: {before} -> {after}")
        elif before != after:
            changes += 1
    for k in sorted(set(old) - set(new)):
        print(f"removed   {k}")
    print(f"{changes} other runs changed in digits, convergence flag or evaluations")
    write_baseline(new)
    print(f"wrote {len(new)} runs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
