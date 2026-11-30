Benchmark problems
==================

.. module:: piazzi.benchmark

Named test problems for comparing solvers, each with its starting points, bounds and known optimum.
``import piazzi`` does not load this module: ``import piazzi.benchmark`` does. A problem is named
``"<family>.<problem>"``, may have aliases, and is built by :func:`get_problem`; :func:`list_problems` shows
the canonical names with their aliases.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Family
     - Problems
   * - ``mgh``
     - The bounded problems of Moré, Garbow and Hillstrom, as in Ceres Solver: ``"mgh.pb3"``, ``"mgh.pb4"``,
       ``"mgh.pb5"``, ``"mgh.pb7"``, ``"mgh.pb9"``, ``"mgh.pb11"``, ``"mgh.pb12"``, ``"mgh.pb14"``, ``"mgh.pb16"``
       and ``"mgh.pb18"``, from the three starts of the paper. Problem 1, Rosenbrock, is ``"mgh.pb1"``, an alias of
       ``"scipy.rosen"``.
   * - ``nist.strd``
     - The 27 nonlinear regression problems of the NIST Statistical Reference Datasets, by NIST's names
       (``"nist.strd.MGH09"``), with certified parameters. The data files are downloaded on first use.
   * - ``bal``
     - Bundle adjustment on a manifold, from Bundle Adjustment in the Large: ``"bal.ladybug_49"``. The data file is
       downloaded on first use.
   * - ``scipy``
     - Problems from SciPy's test suite: ``"scipy.rosen"`` (the n-dimensional Rosenbrock function of
       :func:`scipy.optimize.rosen`, with ``n``), ``"scipy.bvp"``, ``"scipy.broyden_tridiagonal"`` and
       ``"scipy.entropy"`` (a scalar function without residuals).

.. autofunction:: get_problem
.. autofunction:: list_problems
.. autoclass:: BenchmarkProblem
   :members: family, x0, n, is_least_squares, objective, log_relative_error, parameter_digits
