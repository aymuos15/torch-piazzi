# Changelog

## Unreleased

- `x_scale=` for `least_squares`, `lbfgs`, `minimize` (with `method="lbfgs"`) and `finite_difference`, as in SciPy (#61): the solver works in `y = x / x_scale`, so that the identity Hessian of L-BFGS, the identity damping and trust region of `lm` and `dogleg`, `max_step`, `step_tol` and the finite-difference step are measured in comparable units, for variables of different sizes or for the translation (units of `x`) and rotation (radians) of `SE3`. The solution is unchanged. `piazzi.Scaled(manifold, scale)` is the manifold it builds, also usable on one factor of a `Product`. L-BFGS on `SE3` takes about a quarter of the evaluations in the registration test.
- New example notebook, `notebooks/xray_registration.ipynb` (#58): the `nanodrr` 2D/3D registration tutorial with piazzi, on `SE3` and `correlation_residual`, comparing seven optimisers (and the effect of `x_scale`) from random starts on a weighted count of evaluations, with a smoke path on a random volume. The notebook downloads the DeepFluoro CT into the new git-ignored `data/downloads/` folder (`data/README.md`), and `nanodrr` joins the `notebooks` dependency group (it is not a dependency of the library).
- **Behaviour change:** Levenberg-Marquardt with `damping="marquardt"` scales its damping by the largest `diag(H)` seen so far, as MINPACK does (`trf` already did), instead of the current `diag(H)`, and `max_rejections` defaults to 20 (it was 6), as for `dogleg` and `trf`. On the NIST StRD benchmark `lm` now solves MGH17 from NIST's start 1 (25 of 27 problems from that start, MINPACK 26, Ceres 25) and no longer reports `converged=False` at the minimiser on the runs that it solves. MGH10 from start 1 is solved with a tiny initial damping, `tau=1e-14` (26 of 27 problems from that start, only BoxBOD fails, as for MINPACK); the default `tau=1e-3` is unchanged, since a tiny `tau` can double the evaluations on easy problems (#54). The ridge of Gauss-Newton and the dog-leg scaling are unchanged. The bundle-adjustment notebook runs a few more iterations before its `ftol` test stops it.
- New example notebook, `notebooks/nist_strd.ipynb`: the 27 NIST StRD nonlinear regression problems, scored by correct digits, with `lm`, `gn`, `dogleg` and `trf` compared with SciPy, Ceres Solver 2.2.0 and the generic solvers of `piazzi.minimize`. A slow test (`pytest -m slow tests/test_nist_benchmark.py`, not run by default) checks every piazzi solver on the benchmark against a stored baseline.
- `varpro_residual` and `correlation_residual` (#46): differentiable residuals that eliminate linear parameters, for use with `least_squares`. `varpro_residual(Phi, y)` is variable projection (Golub and Pereyra), with the full or Kaufman Jacobian, weights and batched blocks, and returns the coefficients for `has_aux=True`. `correlation_residual(f, g)` maximises the weighted correlation coefficient of two signals that may both depend on the parameters, or by default its absolute value, whose residual is a better Gauss-Newton model far from the solution. A new notebook, *Variable projection*, compares them with the joint fit.
- `least_squares` raises a `TypeError` that suggests `has_aux=True` when the residual function returns a tuple, and a `ValueError` when it returns anything but a pair (tuple or list) with `has_aux=True`.
- `piazzi.scipy.least_squares` gains `has_aux`, as in `least_squares`: `aux` comes from SciPy's last evaluation at the final point (with one more evaluation if SciPy did not end there), and reaches the callback when SciPy's last evaluation was at the iterate.
- `lbfgs` gains `line_search="hager_zhang"`, the CG_DESCENT line search of Hager and Zhang (ported from LineSearches.jl), with approximate Wolfe conditions that stay meaningful near a minimiser in float32. `hz_epsilon` bounds how far such a step may raise the loss (`0` keeps every step monotone). Each trial needs its gradient, as with strong Wolfe. AGENTS.md now allows this documented tolerance to the "never step uphill" rule.
- **Breaking:** `lbfgs_armijo` is now `lbfgs` (and `method="lbfgs"` in `minimize`), with a `line_search="armijo" | "strong_wolfe"` argument. The default is unchanged. Strong Wolfe (Nocedal and Wright, Algorithms 3.5 and 3.6, with cubic interpolation, as in `torch.optim.LBFGS`) guarantees positive curvature pairs but evaluates the gradient at every trial point, so a rejected trial counts in `n_fun_grad`, not `n_fun`; `value_fun` is ignored. The line searches live in the private `_line_search` module so that other solvers can share them.
- Strip local `+...` version identifiers during `workflow_dispatch` builds so untagged branches can be dry-run on TestPyPI.
- Update the README and documentation for PyPI installation, and add a maintainer release guide.

## 0.1.0a1

First alpha pre-release on PyPI:

- Solvers: L-BFGS with an Armijo line search, Gauss-Newton, Levenberg-Marquardt and Powell's dog-leg trust region (`dogleg`, `method="dogleg"`; traditional and subspace, after Ceres Solver), `least_squares` with robust losses, and `minimize` with `torch.optim` optimisers.
- `finite_difference`, a wrapper that gives black-box objectives finite-difference derivatives.
- Manifolds (`SO3`, `SE3`, `Product`, `Subset`) and batched Lie-group maps.
- Sparse normal equations, a `linear_solver` hook with dense and CG solvers, and `damping="marquardt"`.
- Optional SciPy wrappers (`piazzi.scipy`).
- Optional PyPose wrapper (`piazzi.pypose`): its Gauss-Newton and Levenberg-Marquardt with piazzi's stopping rules and evaluation counts.
- Device tests on the CPU, CUDA and MPS, in float32 and float64.
- Float32 runs that reach a minimiser near a zero residual report convergence (`step below the resolution of x`), judged entry by entry at each point's scale (`Manifold.entry_scale`).
- `step_tol` is judged on a step that estimates the distance to the minimiser, so heavy Levenberg-Marquardt damping or a long backtracking line search no longer ends a run as converged far from a minimiser.
- `trf` (`least_squares(method="trf", bounds=(lb, ub))`): Trust Region Reflective with bound constraints, after SciPy and Branch, Coleman and Li; exact (More) and subspace trust-region solvers, dense or sparse `H`. Bounds do not combine with `manifold=` yet.
- `minimize(..., bounds=...)` / `lbfgs(..., bounds=...)`: L-BFGS-B (generalised Cauchy point, subspace minimisation, projected line search), with the Armijo, strong Wolfe and Hager-Zhang searches; `bounds` takes a `(lb, ub)` pair, an `(n, 2)` tensor or a `scipy.optimize.Bounds`.
- Optional `ftol`, `gtol` and `xtol` stopping criteria (off by default) for `gauss_newton`, `dogleg` and `lbfgs`, hence `least_squares` and `minimize`; each ends the run as converged with its own `message`.
- Notebooks: robust regression, Rosenbrock, bundle adjustment.
- This documentation site.
- Requires Python 3.11 and PyTorch 2.15 or later, and CI tests the lowest allowed versions of every dependency.
- `print_progress`, a callback that prints a table of a run's progress, and `verbose=` on every solver and wrapper to use it.
- Dynamic PEP 440 versioning from git tags via `hatch-vcs`, and a Trusted Publishing GitHub Actions workflow for TestPyPI and PyPI.
