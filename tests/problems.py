"""Test cases ported to PyTorch from SciPy's test suite.

The problems themselves are defined in :mod:`piazzi.benchmark`, which has the licence too; this module has the
starting points and the expected results of the tests, on those problems. Least-squares problems come from
``scipy/optimize/tests/test_least_squares.py`` and scalar problems from ``scipy/optimize/tests/test_optimize.py``.
They are shared by the ported tests and by the differential tests that run each problem through both piazzi and
``piazzi.scipy``.

Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.
All rights reserved.

Redistribution and use in source and binary forms, with or without modification, are
permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of
   conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice, this list of
   conditions and the following disclaimer in the documentation and/or other materials
   provided with the distribution.
3. Neither the name of the copyright holder nor the names of its contributors may be used
   to endorse or promote products derived from this software without specific prior
   written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS
OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE
GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED
AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED
OF THE POSSIBILITY OF SUCH DAMAGE.
"""

from dataclasses import dataclass, field

import torch

import piazzi.benchmark

get_problem = piazzi.benchmark.get_problem

# The problems of piazzi.benchmark that the tests use as plain functions.
rosen = get_problem("scipy.rosen").objective  # scipy.optimize.rosen: the n-dimensional Rosenbrock function
fun_rosenbrock = get_problem("scipy.rosen").fun  # its residuals; for two parameters, [10 * (x[1] - x[0]**2), 1 - x[0]]
fun_trivial = get_problem("scipy.trivial").fun
fun_2d_trivial = get_problem("scipy.trivial_2d").fun
fun_bvp = get_problem("scipy.bvp").fun
fun_broyden_tridiagonal = get_problem("scipy.broyden_tridiagonal").fun
entropy = get_problem("scipy.entropy").objective


@dataclass
class LsqProblem:
    name: str
    fun: object
    x0: torch.Tensor
    x_opt: torch.Tensor | None = None  # known minimiser, if unique
    max_cost: float | None = None  # otherwise, the cost the solver must reach
    tol: dict = field(default_factory=dict)  # extra solver options


def _lsq(label, name, start=0, max_cost=None):
    pb = get_problem(name)
    return LsqProblem(label, pb.fun, pb.starts[start], x_opt=pb.x_star if max_cost is None else None, max_cost=max_cost)


LSQ_PROBLEMS = [
    _lsq("trivial", "scipy.trivial"),
    _lsq("2d_trivial", "scipy.trivial_2d"),
    _lsq("rosenbrock", "scipy.rosen", start=3),  # from SciPy's start (-2, 1)
    _lsq("rosenbrock_cropped", "scipy.rosen_cropped", max_cost=1e-14),
    _lsq("bvp", "scipy.bvp", max_cost=0.5),
    _lsq("broyden_tridiagonal", "scipy.broyden_tridiagonal", max_cost=1e-14),
]


@dataclass
class ScalarProblem:
    name: str
    fun: object
    x0: torch.Tensor
    x_opt: torch.Tensor


def _scalar(label, name, start=0, **parameters):
    pb = get_problem(name, **parameters)
    assert pb.x_star is not None
    return ScalarProblem(label, pb.objective, pb.starts[start], pb.x_star)


SCALAR_PROBLEMS = [
    _scalar("entropy", "scipy.entropy"),
    _scalar("rosen_2d", "scipy.rosen"),
    _scalar("rosen_10d", "scipy.rosen", start=4, n=10),  # from the origin
    _scalar("square_1d", "scipy.square"),
]
