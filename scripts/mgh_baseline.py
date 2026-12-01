"""Regenerate tests/mgh_baseline.json, the baseline of the Moré-Garbow-Hillstrom benchmark test.

Usage: uv run python scripts/mgh_baseline.py

Runs every solver of tests/mgh_benchmark.py on the 35 problems from the paper's three starts (about 40 seconds), writes
the baseline, and prints what changed compared with the previous one. Review the changes before committing: a run that
is no longer solved (BROKEN) is a regression to explain in the commit message, and a confirmed improvement (FIXED, more
digits, fewer evaluations) is to be recorded by committing the new baseline (see AGENTS.md).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))

import mgh_benchmark as bench


def main() -> int:
    old = bench.read_baseline()
    new = {
        bench.key(solver, problem, start): bench.run(solver, problem, start)
        for solver in bench.SOLVERS
        for problem in bench.PROBLEMS
        for start in bench.STARTS
    }
    changes = 0
    for k in sorted(new):
        before, after = old.get(k), new[k]
        if before is None:
            if old:  # without a previous baseline, everything is new
                print(f"new       {k}: {after}")
        elif (before["lre"] >= bench.SOLVED) != (after["lre"] >= bench.SOLVED):
            print(f"{'FIXED' if after['lre'] >= bench.SOLVED else 'BROKEN'}     {k}: {before} -> {after}")
        elif before != after:
            changes += 1
    for k in sorted(set(old) - set(new)):
        print(f"removed   {k}")
    print(f"{changes} other runs changed in digits, convergence flag, evaluations or error")
    bench.write_baseline(new)
    default = sum(bench.in_default_run(k.split("|")[0], v) for k, v in new.items())
    solved = sum(v["lre"] >= bench.SOLVED for v in new.values())
    print(f"wrote {len(new)} runs: {solved} solved, {default} in the default test")
    return 0


if __name__ == "__main__":
    sys.exit(main())
