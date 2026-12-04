# Benchmark problems

`piazzi.benchmark` has named problems with known solutions, to test a solver, to compare solvers, or to see how a method behaves on a hard case. `import piazzi` does not load it; `import piazzi.benchmark` does.

```python
import torch
import piazzi
import piazzi.benchmark

pb = piazzi.benchmark.get_problem("nist.strd.MGH09")
res = piazzi.least_squares(pb.fun, pb.starts[1])  # NIST's start 2
print(res.converged, f"{pb.parameter_digits(res.x):.1f} correct digits")
```

{func}`piazzi.benchmark.get_problem` returns a {class}`~piazzi.benchmark.BenchmarkProblem`, and {func}`piazzi.benchmark.list_problems` lists the names. The tensors of a problem are on the device and in the dtype that you ask for (`get_problem(name, dtype=torch.float32, device="mps")`), and its functions follow the dtype and device of their argument.

## Names

A problem is named `"<family>.<problem>"`:

| Family | Problems | Data |
|---|---|---|
| `mgh` | the 35 Moré-Garbow-Hillstrom problems, numbered as in the paper (`"mgh.pb2"` to `"mgh.pb35"`, and `"mgh.pb1"`), with the variable sizes as parameters | none |
| `nist.strd` | the 27 NIST StRD nonlinear regression problems, by NIST's names (`"nist.strd.Thurber"`), with certified values | downloaded |
| `bal` | bundle adjustment on SE(3) cameras from Bundle Adjustment in the Large, named by family and number of cameras (`"bal.ladybug_49"`, `"bal.dubrovnik_16"`) | downloaded |
| `scipy` | problems from SciPy's test suite: `"scipy.rosen"`, `"scipy.bvp"`, `"scipy.broyden_tridiagonal"`, `"scipy.entropy"`, and small ones (`"scipy.trivial"`, `"scipy.trivial_2d"`, `"scipy.rosen_cropped"`, `"scipy.square"`) | none |

A name can have **aliases**: other names for the same problem. `list_problems()` returns each canonical name with its aliases, and `list_problems("mgh")` the problems of a family, found by their canonical name or an alias.

```python
print(piazzi.benchmark.list_problems("mgh")["scipy.rosen"])  # ('mgh.pb1',)
```

NIST's `MGH09`, `MGH10` and `MGH17` are the Moré-Garbow-Hillstrom problems 15, 10 and 17, with NIST's data and certified values and its own two starts (its start 2 is the MGH start `x0`, and its start 1 is `100 * x0`). They are separate problems, not aliases, because the starts differ; `metadata["mgh"]` names the MGH problem.

Rosenbrock from (-1.2, 1) is problem 1 of Moré, Garbow and Hillstrom, so `"mgh.pb1"` is `"scipy.rosen"` with its default size. Some problems have **parameters**, given as keyword arguments (`get_problem("mgh.pb20", n=9)` is Watson with 9 parameters; the defaults are the sizes of the paper's tables, except for Box three-dimensional and Gulf, whose default is the 3 residuals of the optimum that Ceres Solver lists): `get_problem("scipy.rosen", n=10)` is the 10-dimensional chain, and it records `n` in `pb.metadata["parameters"]`, because the name alone does not say which size it is. An alias stands for one problem, so one that fixes parameters takes none: `get_problem("mgh.pb1", n=10)` raises an error instead of returning a different problem under the name of problem 1.

The Moré-Garbow-Hillstrom problems are the unconstrained ones of the paper, from the starts `x0`, `10 * x0` and `100 * x0` and with the minimum that the paper lists. Ten of them (3, 4, 5, 7, 9, 11, 12, 14, 16 and 18) also exist with the bounds that Gay gave them and the constrained optimum that Ceres Solver tests: `get_problem("mgh.pb12", bounded=True)`. Their starts are then projected onto the bounds, and the optimum is known for Ceres's sizes (the defaults) and, for Box three-dimensional (`m=10`) and Gulf (`m=99`), for the sizes of Gay's own table.

The bundle adjustment problems are eight of [Bundle Adjustment in the Large](https://grail.cs.washington.edu/projects/bal/), from BAL's initial guess, chosen so that {func}`piazzi.schur_solver`, whose reduced system and `V^-1 W^T` are dense, can solve them:

| Problem | Cameras | Points | Observations | Best known cost |
|---|---:|---:|---:|---:|
| `"bal.ladybug_49"` | 49 | 7776 | 31843 | 13344.30081 |
| `"bal.ladybug_73"` | 73 | 11032 | 46122 | 17099.47197 |
| `"bal.trafalgar_21"` | 21 | 11315 | 36455 | 30378.6358 |
| `"bal.trafalgar_50"` | 50 | 20431 | 73967 | 51609.14105 |
| `"bal.dubrovnik_16"` | 16 | 22106 | 83718 | 18033.90348 |
| `"bal.dubrovnik_88"` | 88 | 64298 | 383937 | 288345.8975 |
| `"bal.ladybug_138"` | 138 | 19878 | 85217 | 59386.90873 |
| `"bal.venice_52"` | 52 | 64053 | 347173 | 253546.3149 |

A bundle adjustment has no certified minimum, so `optimal_cost` is `None`; `metadata["best_known_cost"]` is the lowest cost `0.5 * ‖r‖²` known without a robust loss, from long runs of piazzi's Levenberg-Marquardt with the Schur solver, or a lower end of a run of the regression benchmark (dogleg on `"bal.ladybug_138"`). For `"bal.dubrovnik_16"` it agrees with the final cost that Ceres Solver prints for the same file in its [FAQ](http://ceres-solver.org/solving_faqs.html), 1.803391e+04, from the same initial cost, 4.185660e+06.

## What a problem holds

| Attribute | Contents |
|---|---|
| `name`, `title`, `reference` | the canonical name, a title, and where the problem and its optimum come from |
| `fun` | the residuals `r(x)`, shape `(m,)`, for the least-squares solvers (`None` for a scalar function) |
| `objective(x)` | the scalar objective for the minimisers: the cost `0.5 * ‖r‖²`, or the literature's own function when it differs (`scipy.rosen`) |
| `starts`, `x0` | the starting points, the first being `x0`: the Moré-Garbow-Hillstrom problems have `x0`, `10 * x0` and `100 * x0` (projected onto the bounds), the NIST problems their start 1 and start 2 |
| `bounds` | lower and upper bounds, or `None` |
| `x_star`, `optimal_cost` | the known minimiser (the certified parameters of NIST) and the minimum of `0.5 * ‖r‖²`, where known |
| `manifold`, `blocks` | for bundle adjustment, the manifold of the parameters and the {class}`piazzi.ResidualBlocks` with the sparse normal equations |
| `metadata` | what else the family says: the NIST difficulty level and data, the sizes of a bundle adjustment, the parameters of the problem |

## Running and scoring

```python
pb = piazzi.benchmark.get_problem("mgh.pb12")  # Box three-dimensional, with bounds
res = piazzi.least_squares(pb.fun, pb.starts[1], method="trf", bounds=pb.bounds)
print(f"{pb.log_relative_error(res.fun.item()):.1f} correct digits of the cost")  # Ceres counts 4 as solved

pb = piazzi.benchmark.get_problem("scipy.rosen", n=10)
res = piazzi.minimize(pb.objective, pb.x0)  # a minimiser takes the scalar objective
```

Two measures count correct digits, as the original benchmarks do. {meth}`~piazzi.benchmark.BenchmarkProblem.log_relative_error` compares a cost with `optimal_cost`, as Ceres Solver does. {meth}`~piazzi.benchmark.BenchmarkProblem.parameter_digits` compares the parameters with `x_star`, as NIST does: the number of correct digits of the least accurate parameter, at most 11, with the interchangeable terms of the Lanczos and Gauss models put in order first.

A bundle adjustment is solved from its blocks on its manifold, as in the {doc}`bundle adjustment notebook <../examples/bundle_adjustment>`:

```python
pb = piazzi.benchmark.get_problem("bal.ladybug_49")
res = piazzi.least_squares_system(
    pb.blocks.system,
    pb.x0,
    method="lm",
    manifold=pb.blocks.manifold,
    value_fun=pb.blocks.value,
    damping="marquardt",
    max_step=1e3,
    linear_solver=piazzi.schur_solver(n_eliminate=3 * pb.metadata["n_points"], block_size=3),
)
```

## Benchmark CLI

List the solver adapters and generate an offline smoke report:

```bash
python -m piazzi.benchmark list-solvers
python -m piazzi.benchmark run --smoke --out report.json
python -m piazzi.benchmark report report.json --html report.html
```

Use `--suite mgh`, `--suite nist` or `--suite bal`, or repeat `--problem`
and `--solver` to select a smaller comparison. `--bounded` includes the
bounded variants of selected MGH problems. `--start` takes a zero-based index
and can be repeated. `--max-iter` sets the per-case budget; SciPy least
squares takes it as a function-evaluation budget. For MPS use
`--device mps --dtype float32`. Smoke runs use only problems without
downloaded data, start index 0 by default and at most three iterations.
Pass `--nist-settings` to use the same tolerances, solver variants and
budgets as the NIST notebook and its slow regression test. List those
solver names with `list-solvers --nist-settings`.

Use `run --mgh-settings --out mgh.json` to run the MGH regression benchmark:
its seven solvers on all 35 problems from their three starts, and `trf` and
`dogleg-box` (dogleg with `region="box"`) on the ten problems with Gay's
bounds, named `mgh.pb4:bounded` and so on in the report. This preset
uses 1,000 iterations for the residual solvers, 5,000 for the scalar
minimisers and strong Wolfe line search for L-BFGS. List these solvers with
`list-solvers --mgh-settings`.

The JSON report has a schema version, run metadata, a problem table and
one row per solver and starting point. The three evaluation counts come
directly from the solver. On least-squares problems all adapters use the
same half-squared residual norm, including the scalar minimisers. Failures
and unsupported solver/problem combinations are recorded as rows so an
individual solver failure does not stop the sweep. `solved` uses known
optima where available, separately from the solver's convergence flag: the
`converged` status is what the solver reported, which the report does not check
(see [issue 151](https://github.com/cai4cai/torch-piazzi/issues/151)). The run
metadata records the command line, so that a report can be repeated.

The standalone report lists all runs and tabulates performance and data
profiles for each evaluation count separately, on comparable cases, each
comparing the solvers that count that kind of evaluation.
The {doc}`published reports <../benchmark-reports>` let you select an archived
version and runner and see profile curves alongside the tables. Commit the JSON
at `docs/benchmarks/<version>/<runner>.json` to include it in the Sphinx build:

```bash
uv run python -m piazzi.benchmark run --mgh-settings --runner linux-x86-cpu \
  --out docs/benchmarks/<version>/linux-x86-cpu.json
```

Replace `<version>` with the piazzi version without its local part (the
`+g...` suffix of a development build: the commit is recorded in the report)
and choose a runner label that identifies the machine and device. The report
records the Python and PyTorch versions, device, dtype, solver settings and
command used for that run. The counts of a run can differ on another platform,
since rounding differs between CPUs, libraries and PyTorch builds.

The CLI uses the same eight BAL problems as the benchmark registry and regression tests.
A problem without a known optimum (BAL, `scipy.bvp`, the scalar-only problems) is scored
against the best cost that any run of that problem reached in the sweep: the report records
it as `best_observed_cost`, and the `digits` and `solved` of its rows are relative to it. For BAL,
this is separate from the registry's `best_known_cost` used by the regression tests. The CLI reference
does not certify a global optimum. It makes the best run solved by construction; the solver's own
`converged` flag stays a separate column.

The default starts are the first three of each problem (`--start` selects others). The report
is rewritten after each problem, so an interrupted run leaves what has run. A problem that
cannot be built (a download that failed, a start that does not exist) is listed under
`failures` in the report and printed to the standard error, the sweep goes on, and the
command exits with status 1. The git commit and dirty flag of a run are recorded only when
piazzi runs from its own checkout.

## Data

The NIST and BAL files are downloaded the first time that a problem needs them, and kept. They go to `PIAZZI_DATA_DIR` if that environment variable is set; otherwise to `data/downloads/` of the repository, when piazzi runs from a clone of it; otherwise to a per-user cache folder (`~/.cache/piazzi/downloads`, `~/Library/Caches/piazzi/downloads` or `%LOCALAPPDATA%\piazzi\downloads`). piazzi never writes into the folder that you started Python from. The sources, sizes and terms of use are in [`data/README.md`](https://github.com/cai4cai/torch-piazzi/blob/main/data/README.md).
