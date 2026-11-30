"""Test cases ported to PyTorch from SciPy's test suite.

The problems that are also benchmarks (Rosenbrock, the boundary value problem, Broyden tridiagonal and the
entropy maximisation) are defined in :mod:`piazzi.benchmark`, which has the licence too; this module has the
starting points and the expected results of the tests, and the small problems that only tests use.
Least-squares problems come from ``scipy/optimize/tests/test_least_squares.py`` and scalar
problems from ``scipy/optimize/tests/test_optimize.py``. They are shared by the ported tests
and by the differential tests that run each problem through both piazzi and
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

F64 = torch.float64

# The benchmark problems that the tests use as plain functions.
_rosen = piazzi.benchmark.get_problem("scipy.rosen")
_bvp = piazzi.benchmark.get_problem("scipy.bvp")
_broyden = piazzi.benchmark.get_problem("scipy.broyden_tridiagonal")
_entropy = piazzi.benchmark.get_problem("scipy.entropy")

rosen = _rosen.objective  # scipy.optimize.rosen: the n-dimensional Rosenbrock function
fun_rosenbrock = _rosen.fun  # its residuals; for two parameters, [10 * (x[1] - x[0]**2), 1 - x[0]]
fun_bvp = _bvp.fun
fun_broyden_tridiagonal = _broyden.fun
entropy = _entropy.objective
ENTROPY_SOLUTION = _entropy.x_star

assert fun_rosenbrock is not None and fun_bvp is not None and fun_broyden_tridiagonal is not None


# Least-squares residual functions only the tests use (test_least_squares.py).


def fun_trivial(x, a=0.0):
    return (x - a) ** 2 + 5.0


def fun_2d_trivial(x):
    return torch.stack([x[0], x[1]])


def jac_rosenbrock(x):
    return torch.stack([torch.stack([-20 * x[0], torch.full_like(x[0], 10.0)]), torch.tensor([-1.0, 0.0]).to(x)])


def fun_rosenbrock_cropped(x):
    """One residual, two parameters (m < n): SciPy's ``method="lm"`` rejects it."""
    return fun_rosenbrock(x)[:1]


@dataclass
class LsqProblem:
    name: str
    fun: object
    x0: torch.Tensor
    x_opt: torch.Tensor | None = None  # known minimiser, if unique
    max_cost: float | None = None  # otherwise, the cost the solver must reach
    tol: dict = field(default_factory=dict)  # extra solver options


LSQ_PROBLEMS = [
    LsqProblem("trivial", fun_trivial, torch.tensor([2.0], dtype=F64), x_opt=torch.zeros(1, dtype=F64)),
    LsqProblem("2d_trivial", fun_2d_trivial, torch.tensor([3.0, -4.0], dtype=F64), x_opt=torch.zeros(2, dtype=F64)),
    LsqProblem("rosenbrock", fun_rosenbrock, torch.tensor([-2.0, 1.0], dtype=F64), x_opt=torch.ones(2, dtype=F64)),
    LsqProblem("rosenbrock_cropped", fun_rosenbrock_cropped, torch.tensor([-2.0, 1.0], dtype=F64), max_cost=1e-14),
    LsqProblem("bvp", fun_bvp, _bvp.x0, max_cost=0.5),
    LsqProblem("broyden_tridiagonal", fun_broyden_tridiagonal, _broyden.x0, max_cost=1e-14),
]


# Scalar functions (test_optimize.py).


@dataclass
class ScalarProblem:
    name: str
    fun: object
    x0: torch.Tensor
    x_opt: torch.Tensor


SCALAR_PROBLEMS = [
    ScalarProblem("entropy", entropy, _entropy.x0, ENTROPY_SOLUTION),
    ScalarProblem("rosen_2d", rosen, torch.tensor([-1.2, 1.0], dtype=F64), torch.ones(2, dtype=F64)),
    ScalarProblem("rosen_10d", rosen, torch.zeros(10, dtype=F64), torch.ones(10, dtype=F64)),
    ScalarProblem("square_1d", lambda x: (x * x).sum(), torch.tensor([0.1], dtype=F64), torch.zeros(1, dtype=F64)),
]
