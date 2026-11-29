"""Bound-constrained tests ported from Ceres Solver, run on :func:`piazzi.trf` and on bounded :func:`piazzi.lbfgs`.

Sources (ceres-solver, master; the licence is in ``problems_mgh.py``):

- ``examples/more_garbow_hillstrom.cc``: the bounded Moré-Garbow-Hillstrom problems, with Ceres's success rule
  (``-log10`` of the relative error of ``2 * cost`` against the constrained optimum is at least 4) and its three
  starting points per problem (``10**trial * x0``). See ``problems_mgh.py``.
- ``internal/ceres/trust_region_minimizer_test.cc``: ``GradientToleranceConvergenceUpdatesStep``, where the
  solution lies on a bound.
- ``internal/ceres/program_test.cc``: ``InfeasibleParameterBlock`` (a lower bound above the upper one is
  rejected, with the word "infeasible").

Differences from Ceres:

- Ceres projects a starting point outside the bounds onto them. :func:`piazzi.lbfgs` does too, but
  :func:`piazzi.trf` raises (as SciPy's does), so the starting points are projected here.
- Ceres's line-search minimiser (its L-BFGS) rejects bounds (``line_search_preprocessor_test.cc``,
  ``ParameterBlockHasBounds``); piazzi's bounded L-BFGS is L-BFGS-B, so that test is not ported.
- The residual of the objective in :func:`piazzi.lbfgs` is ``0.5 * |r|^2``, as in Ceres (the problems' optima
  are those of ``2 * cost``).
- Ceres's table of the problems it solves is not in the repository, so the problems marked ``xfail`` below are
  the ones that this port does not solve; each says why.
"""

import math

import pytest
import torch
from problems_mgh import F64, MGH, log_relative_error

import piazzi

SOLVERS = ["trf-exact", "trf-subspace", "lbfgs"]


def projected_start(p, trial):
    lb, ub = torch.tensor(p.lb, dtype=F64), torch.tensor(p.ub, dtype=F64)
    return torch.minimum(torch.maximum(torch.tensor(p.x0, dtype=F64) * 10.0**trial, lb), ub), (lb, ub)


def solve(solver, fun, x0, bounds):
    if solver == "lbfgs":
        return piazzi.lbfgs(
            lambda x: 0.5 * fun(x).square().sum(),
            x0,
            bounds=bounds,
            line_search="strong_wolfe",  # extrapolates up to the box: the badly scaled problems need it
            max_iter=2000,
            step_tol=0.0,
            xtol=1e-9,  # relative: an absolute step_tol is out of reach at |x| ~ 1e6 (Brown badly scaled)
            max_step=1e7,
        )
    tr_solver = solver.split("-")[1]
    return piazzi.least_squares(
        fun, x0, method="trf", bounds=bounds, tr_solver=tr_solver, max_iter=1000, step_tol=1e-10
    )


# Problems this port does not solve, per solver.
GULF = "Gulf (as Ceres writes the residual): every solver here stops in a local minimum above the optimum"
WOOD = "Wood: L-BFGS-B with an Armijo search ends in another local minimum (SciPy's, with a Wolfe search, does not)"
POWELL = "Powell badly scaled from a start on the bounds: SciPy's L-BFGS-B also stops far from the optimum"
XFAIL = {
    ("trf-exact", 11): GULF,
    ("trf-subspace", 11): GULF,
    ("lbfgs", 11): GULF,
    ("lbfgs", 14): WOOD,
}
XFAIL_TRIAL0 = {("lbfgs", 3): POWELL}


def cases():
    for solver in SOLVERS:
        for p in MGH:
            for trial in (0, 1, 2):
                reason = XFAIL.get((solver, p.number)) or (XFAIL_TRIAL0.get((solver, p.number)) if trial == 0 else None)
                marks = [pytest.mark.xfail(reason=reason, raises=AssertionError, strict=True)] if reason else []
                yield pytest.param(solver, p, trial, id=f"{solver}-{p.number}-{p.name}-t{trial}", marks=marks)


@pytest.mark.parametrize(("solver", "problem", "trial"), list(cases()))
def test_more_garbow_hillstrom_with_bounds(solver, problem, trial):
    """Ceres: examples/more_garbow_hillstrom.cc, the constrained problems (solved at 4 correct digits)."""
    x0, bounds = projected_start(problem, trial)
    res = solve(solver, problem.fun, x0, bounds)
    assert log_relative_error(2.0 * res.fun.item(), problem.optimal) >= 4.0, (res.message, res.fun.item())
    assert ((res.x >= bounds[0]) & (res.x <= bounds[1])).all()


@pytest.mark.parametrize("solver", SOLVERS)
def test_gradient_tolerance_convergence_updates_step(solver):
    """Ceres: TrustRegionMinimizer.GradientToleranceConvergenceUpdatesStep. The residual 10 - exp(x) has its
    minimiser at ln 10 < 3, so with a lower bound of 3 the solution is on the bound."""
    x0 = torch.tensor([5.0], dtype=F64)
    bounds = (torch.tensor([3.0], dtype=F64), torch.tensor([math.inf], dtype=F64))
    res = solve(solver, lambda x: 10.0 - torch.exp(x), x0, bounds)
    expected_cost = 0.5 * (10.0 - math.exp(3.0)) ** 2
    assert res.converged, res.message
    # L-BFGS-B reaches the bound exactly; trf stays strictly inside it, within a few ulps.
    assert res.x.item() == pytest.approx(3.0, abs=1e-12 if solver == "lbfgs" else 1e-9)
    assert res.fun.item() == pytest.approx(expected_cost, rel=1e-9)
    assert res.x.item() >= 3.0


@pytest.mark.parametrize("solver", SOLVERS)
def test_infeasible_bounds_are_rejected(solver):
    """Ceres: Program.InfeasibleParameterBlock (lower 2 above upper 1)."""
    x0 = torch.zeros(2, dtype=F64)
    bounds = (torch.tensor([2.0, -1.0], dtype=F64), torch.tensor([1.0, 1.0], dtype=F64))
    with pytest.raises(ValueError, match="bound"):
        solve(solver, lambda x: x, x0, bounds)
