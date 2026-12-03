"""Regenerate tests/bal_baseline.json, the baseline of the Bundle Adjustment in the Large benchmark test.

Usage: uv run python scripts/bal_baseline.py [--large] [--device DEVICE] [--dtype DTYPE] [--placement PLACEMENT]

Runs every solver of tests/bal_benchmark.py on the subset of BAL problems of the slow test (about six minutes; the
files are downloaded the first time), or with --large on the problems of the very slow tier (about 45 minutes), writes
their runs into the baseline, keeping those of the other tier, and prints what changed. Review the changes before
committing: a run that is no longer solved (BROKEN) is a regression to explain in the commit message,
and a confirmed improvement (FIXED, more digits, fewer evaluations) is to be recorded by committing the new baseline
(see AGENTS.md). A run that ends below the best known cost of its problem is reported as BETTER: update
``BEST_KNOWN_COSTS`` in src/piazzi/benchmark/_bal.py and run this script again.

With --device, --dtype or --placement, the runs are made in that configuration (for example on a GPU in float32, see
Config in tests/bal_benchmark.py) and written to the baseline of that configuration, tests/bal_baseline.<config>.json.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))

import bal_benchmark as bench

import piazzi.benchmark

BETTER = 1e-9  # a cost this far (relative) below the best known one is a better minimum, not rounding


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--large", action="store_true", help="the very slow tier instead of the subset")
    parser.add_argument("--device", default="cpu", help="device of the objective, such as cuda or mps")
    parser.add_argument("--dtype", default="float64", choices=("float32", "float64"))
    parser.add_argument("--placement", default="cpu64", choices=("cpu64", "device"), help="where the solve runs")
    args = parser.parse_args()
    try:
        config = bench.Config(args.device, args.dtype, args.placement)
    except ValueError as err:
        parser.error(str(err))
    if config.unavailable():
        parser.error(config.unavailable())
    problems = bench.LARGE_PROBLEMS if args.large else bench.PROBLEMS
    print(f"configuration: {config}, baseline {config.baseline.name}")

    old = bench.read_baseline(config)
    new = {}
    for problem in problems:
        best = piazzi.benchmark.get_problem(problem).metadata["best_known_cost"]
        if best is None:
            parser.error(
                f"{problem} has no best known cost: add one to BEST_KNOWN_COSTS in src/piazzi/benchmark/_bal.py."
            )
        for solver in bench.SOLVERS:
            for start in bench.STARTS:
                k = bench.key(solver, problem, start)
                new[k] = bench.run(solver, problem, start, config)
                print(f"ran       {k}: {new[k]}", flush=True)
                if new[k]["cost"] < best * (1 - BETTER):
                    print(f"BETTER    {k}: cost {new[k]['cost']!r} is below the best known cost {best!r}")
    changes = 0
    for k in sorted(new):
        before, after = old.get(k), {f: v for f, v in new[k].items() if f != "cost"}
        if before is None:
            if old:  # without a previous baseline, everything is new
                print(f"new       {k}: {after}")
        elif (before["lre"] >= bench.SOLVED) != (after["lre"] >= bench.SOLVED):
            print(f"{'FIXED' if after['lre'] >= bench.SOLVED else 'BROKEN'}     {k}: {before} -> {after}")
        elif before != after:
            changes += 1
    stale = set(old) - set(bench.all_keys())
    for k in sorted(stale):
        print(f"removed   {k}")
    print(f"{changes} other runs changed in digits, convergence flag or evaluations")
    bench.write_baseline({**{k: v for k, v in old.items() if k not in stale}, **new}, config)
    solved = sum(v["lre"] >= bench.SOLVED for v in new.values())
    print(f"wrote {len(new)} runs: {solved} solved")
    return 0


if __name__ == "__main__":
    sys.exit(main())
