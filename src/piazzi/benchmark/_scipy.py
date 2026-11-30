"""Problems ported to PyTorch from SciPy's test suite, and ``scipy.optimize.rosen``.

Least-squares problems come from ``scipy/optimize/tests/test_least_squares.py`` (the discrete boundary value
problem of gh-5556, ``BroydenTridiagonal`` without SciPy's bounds, and Rosenbrock) and scalar ones from
``scipy/optimize/tests/test_optimize.py`` (``CheckOptimize``'s entropy maximisation, and
:func:`scipy.optimize.rosen`, the n-dimensional Rosenbrock function). Get them with
:func:`piazzi.benchmark.get_problem`, as ``"scipy.rosen"`` and so on.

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

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from ._problem import BenchmarkProblem, Builder

REFERENCE = "SciPy's test suite (scipy/optimize/tests/test_least_squares.py and test_optimize.py), BSD-3-Clause"


def rosen_residuals(x: Tensor) -> Tensor:
    """The residuals ``10 (x[i+1] - x[i]^2)`` then ``1 - x[i]`` of the n-dimensional Rosenbrock function."""
    return torch.cat([10 * (x[1:] - x[:-1] ** 2), 1 - x[:-1]])


def rosen(x: Tensor) -> Tensor:
    """:func:`scipy.optimize.rosen`: the sum of ``100 (x[i+1] - x[i]^2)^2 + (1 - x[i])^2``, equal to ``|r|^2``."""
    return (100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2).sum()


def build_rosen(dtype: torch.dtype, device: torch.device | str | None, n: int = 2) -> BenchmarkProblem:
    if n < 2:
        raise ValueError(f"the Rosenbrock function needs n >= 2 parameters, not {n}")
    x0 = torch.tensor([-1.2, 1.0], dtype=dtype, device=device).repeat((n + 1) // 2)[:n]
    return BenchmarkProblem(
        name="scipy.rosen",
        title=f"Rosenbrock, n={n}",
        fun=rosen_residuals,
        starts=(x0,),
        x_star=torch.ones(n, dtype=dtype, device=device),
        optimal_cost=0.0,
        # The literature's objective is |r|^2, twice the cost of the least-squares solvers (the minimiser is the same).
        scalar_fun=rosen,
        reference="Rosenbrock (1960); scipy.optimize.rosen. For n = 2 this is problem 1 of Moré, Garbow and Hillstrom,"
        " from (-1.2, 1). For n >= 4 there is also a local minimum near (-1, 1, ..., 1).",
    )


def bvp_residuals(x: Tensor) -> Tensor:
    """The discrete boundary value problem of SciPy gh-5556, on a square grid of ``x.numel()`` points."""
    n = round(x.numel() ** 0.5)
    x = x.reshape(n, n)
    u = F.pad(x, (1, 1, 1, 1))
    y = u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:] - 4 * x + x**3
    return y.reshape(-1)


def build_bvp(dtype: torch.dtype, device: torch.device | str | None, grid: int = 10) -> BenchmarkProblem:
    return BenchmarkProblem(
        name="scipy.bvp",
        title=f"Discrete boundary value problem, {grid} x {grid} grid",
        fun=bvp_residuals,
        starts=(torch.ones(grid * grid, dtype=dtype, device=device),),
        reference="SciPy gh-5556; " + REFERENCE,
    )


def broyden_tridiagonal_residuals(x: Tensor) -> Tensor:
    """``BroydenTridiagonal.fun`` of SciPy's tests, without its bounds."""
    f = (3 - x) * x + 1
    f = f - F.pad(x[:-1], (1, 0))
    f = f - 2 * F.pad(x[1:], (0, 1))
    return f


def build_broyden_tridiagonal(dtype: torch.dtype, device: torch.device | str | None, n: int = 20) -> BenchmarkProblem:
    return BenchmarkProblem(
        name="scipy.broyden_tridiagonal",
        title=f"Broyden tridiagonal, n={n}",
        fun=broyden_tridiagonal_residuals,
        starts=(-torch.ones(n, dtype=dtype, device=device),),
        optimal_cost=0.0,
        reference="More, Garbow and Hillstrom (1981); " + REFERENCE,
    )


# CheckOptimize: the constrained entropy maximisation problem from the machine translation
# example of Berger et al., Computational Linguistics 22(1):39-72, 1996.
ENTROPY_F = [[1, 1, 1], [1, 1, 0], [1, 0, 1], [1, 0, 0], [1, 0, 0]]
ENTROPY_K = [1.0, 0.3, 0.5]
ENTROPY_SOLUTION = [0.0, -0.524869316, 0.487525860]


def entropy(x: Tensor) -> Tensor:
    """The dual of the maximum entropy problem: ``logsumexp(F x) - K x``."""
    return torch.logsumexp(x.new_tensor(ENTROPY_F) @ x, 0) - x.new_tensor(ENTROPY_K) @ x


def build_entropy(dtype: torch.dtype, device: torch.device | str | None) -> BenchmarkProblem:
    return BenchmarkProblem(
        name="scipy.entropy",
        title="Maximum entropy (machine translation)",
        fun=None,  # a scalar function: there are no residuals
        starts=(torch.zeros(3, dtype=dtype, device=device),),
        # The minimiser is not unique in its first entry (the solutions differ by a constant there).
        x_star=torch.tensor(ENTROPY_SOLUTION, dtype=dtype, device=device),
        scalar_fun=entropy,
        reference="Berger, Della Pietra and Della Pietra, Computational Linguistics 22 (1996); " + REFERENCE,
    )


BUILDERS: dict[str, Builder] = {
    "scipy.rosen": build_rosen,
    "scipy.bvp": build_bvp,
    "scipy.broyden_tridiagonal": build_broyden_tridiagonal,
    "scipy.entropy": build_entropy,
}
