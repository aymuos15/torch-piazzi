"""Benchmark command-line entry point."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

import piazzi

from ._mgh import SPECS
from ._registry import get_problem, list_problems
from ._report import render_html
from ._runner import MGH_SOLVERS, SCHEMA_VERSION, SOLVERS, Solver, nist_solvers, run_case

SUITES = ("mgh", "nist", "bal", "scipy")
SMOKE_PROBLEMS = {"mgh": ("mgh.pb1", "mgh.pb4"), "scipy": ("scipy.rosen", "scipy.square")}
BOUNDED_MGH = frozenset(f"mgh.pb{spec.number}" for spec in SPECS if spec.gay is not None)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m piazzi.benchmark")
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list-solvers", help="list solver names and optional dependencies")
    run = commands.add_parser("run", help="run a set of benchmark problems and write a JSON report")
    run.add_argument("--suite", choices=SUITES, action="append", default=[])
    run.add_argument("--problem", action="append", default=[], help="canonical problem name or alias")
    run.add_argument("--bounded", action="store_true", help="also run Gay's bounded variants of selected MGH problems")
    run.add_argument("--solver", action="append", help="solver name from list-solvers (repeatable)")
    for command in (listing, run):
        settings = command.add_mutually_exclusive_group()
        settings.add_argument("--nist-settings", action="store_true", help="select the NIST notebook's solver preset")
        settings.add_argument("--mgh-settings", action="store_true", help="select the MGH regression solver preset")
    run.add_argument("--start", type=int, action="append", help="zero-based starting point index")
    run.add_argument("--max-iter", type=int, help="per-case budget (max_nfev for SciPy least squares)")
    run.add_argument("--device", default="cpu")
    run.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    run.add_argument("--runner", default=platform.node(), help="label for this machine")
    run.add_argument("--out", type=Path, required=True, help="path to the JSON report")
    run.add_argument("--smoke", action="store_true", help="run a small offline subset with a three-step budget")
    report = commands.add_parser("report", help="render an existing report as standalone HTML")
    report.add_argument("input", type=Path)
    report.add_argument("--html", type=Path, required=True)
    return parser


def _problem_names(args: argparse.Namespace) -> list[str]:
    suites = args.suite
    if not suites and not args.problem:
        suites = ["mgh", "scipy"] if args.smoke else ["mgh", "nist", "bal"]
        if args.mgh_settings:
            suites = ["mgh"]
    names = list(args.problem)
    for suite in suites:
        if args.smoke:
            if suite not in SMOKE_PROBLEMS:
                raise ValueError(f"--smoke has no offline problems for suite {suite!r}; select mgh or scipy")
            names.extend(SMOKE_PROBLEMS[suite])
        else:
            listed = list_problems("nist.strd" if suite == "nist" else suite)
            names.extend("mgh.pb1" if suite == "mgh" and name == "scipy.rosen" else name for name in listed)
    if args.smoke and any(name.startswith(("bal.", "nist.strd.")) for name in names):
        raise ValueError("--smoke cannot construct problems that need downloaded data")
    return list(dict.fromkeys(names))


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_info() -> tuple[str | None, bool | None]:
    source = Path(__file__).resolve().parent
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, stderr=subprocess.DEVNULL, text=True)
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=source, stderr=subprocess.DEVNULL, text=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return commit.strip(), bool(dirty)


def _system_info() -> dict[str, Any]:
    cpu = platform.processor() or platform.machine()
    cpu_info = Path("/proc/cpuinfo")
    if platform.system() == "Linux" and cpu_info.is_file():
        for line in cpu_info.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                cpu = line.partition(":")[2].strip()
                break
    ram = None
    if hasattr(os, "sysconf") and {"SC_PHYS_PAGES", "SC_PAGE_SIZE"} <= os.sysconf_names.keys():
        memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        ram = memory if memory > 0 else None
    return {
        "cpu": cpu,
        "cores": os.cpu_count(),
        "os": platform.platform(),
        "ram_bytes": ram,
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
    }


def _solver_settings(args: argparse.Namespace) -> dict[str, tuple[Solver, int]]:
    if args.mgh_settings:
        return MGH_SOLVERS
    if args.nist_settings:
        residual, scalar = nist_solvers()
        return residual | scalar
    return {name: (solver, 100) for name, solver in SOLVERS.items()}


def _run(args: argparse.Namespace) -> None:
    if args.max_iter is not None and args.max_iter <= 0:
        raise ValueError("--max-iter must be positive")
    device = torch.device(args.device)
    if device.type == "mps" and args.dtype == "float64":
        raise ValueError("MPS requires --dtype float32")
    dtype = torch.float32 if args.dtype == "float32" else torch.float64
    registry = _solver_settings(args)
    names = _problem_names(args)
    solvers = args.solver or (
        ["lm", "lbfgs armijo" if args.nist_settings else "lbfgs"] if args.smoke else list(registry)
    )
    if unknown := set(solvers) - registry.keys():
        raise ValueError(f"unknown solver(s): {', '.join(sorted(unknown))}")
    commit, dirty = _git_info()
    metadata: dict[str, Any] = {
        "runner": args.runner,
        "date": datetime.now(UTC).isoformat(),
        "piazzi": {"version": piazzi.__version__, "commit": commit, "dirty": dirty},
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "scipy": _package_version("scipy"),
            "pypose": _package_version("pypose"),
            "torchmin": _package_version("pytorch-minimize"),
            "torchsparsegradutils": _package_version("torchsparsegradutils"),
        },
        "system": _system_info(),
        "device": str(device),
        "dtype": args.dtype,
        "solve_device": "cpu",
        "solve_dtype": "float64",
        "smoke": args.smoke,
        "nist_settings": args.nist_settings,
        "mgh_settings": args.mgh_settings,
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        metadata["system"].update(gpu=props.name, vram_bytes=props.total_memory, cuda_runtime=torch.version.cuda)
    problems, rows, seen = [], [], set()
    variants = [(name, {}) for name in names]
    if args.bounded:
        variants.extend((name, {"bounded": True}) for name in names if name in BOUNDED_MGH)
    for name, settings in variants:
        problem = get_problem(name, dtype=dtype, device=device, **settings)
        parameters = problem.metadata.get("parameters", {})
        problem_key = (problem.name, json.dumps(parameters, sort_keys=True))
        if problem_key in seen:
            continue
        seen.add(problem_key)
        nvar = problem.n if problem.manifold is None else problem.manifold.tangent_size(problem.x0)
        m = parameters.get("m")
        if problem.family == "bal":
            m = 2 * problem.metadata["n_observations"]
        elif problem.family == "nist":
            m = problem.metadata["y"].numel()
        problems.append(
            {
                "name": problem.name,
                "parameters": parameters,
                "nvar": nvar,
                "m": m,
                "ncon": 0,
                "has_bounds": problem.bounds is not None,
                "objtype": "least_squares" if problem.is_least_squares else "scalar",
                "optimal_cost": problem.optimal_cost,
            }
        )
        default_starts = [0] if args.smoke else range(3 if name == "mgh.pb1" else len(problem.starts))
        starts = args.start if args.start is not None else default_starts
        case_start = len(rows)
        for start in starts:
            if not 0 <= start < len(problem.starts):
                raise ValueError(f"{name} has no start at index {start}")
            for solver in solvers:
                adapter, default_budget = registry[solver]
                budget = args.max_iter if args.max_iter is not None else default_budget
                rows.append(
                    dict(
                        run_case(problem, start, solver, min(3, budget) if args.smoke else budget, adapter),
                        parameters=parameters,
                        nvar=nvar,
                        ncon=0,
                    )
                )
        if problem.family == "bal":
            finite_costs = [row["objective"] for row in rows[case_start:] if row["objective"] is not None]
            problems[-1]["best_observed_cost"] = min(finite_costs, default=None)
    report = {"schema_version": SCHEMA_VERSION, "run": metadata, "problems": problems, "runs": rows}
    _write(args.out, json.dumps(report, allow_nan=False, indent=2) + "\n")


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Run the benchmark command and return its exit status."""
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "list-solvers":
            for name, (solver, _) in _solver_settings(args).items():
                print(f"{name}\t{', '.join(solver.dependencies) or 'required dependencies only'}")
        elif args.command == "run":
            _run(args)
        else:
            _write(args.html, render_html(json.loads(args.input.read_text(encoding="utf-8"))))
    except (OSError, ValueError) as err:
        parser.error(str(err))
    return 0
