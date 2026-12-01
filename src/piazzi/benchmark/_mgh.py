"""The bounded Moré-Garbow-Hillstrom test problems of Ceres Solver's ``examples/more_garbow_hillstrom.cc``.

Ported to PyTorch from ceres-solver (master). That file says: a subset of these problems was augmented with
bounds and used to test bound-constrained optimisation algorithms by D. M. Gay, "A Trust Region Approach to
Linearly Constrained Optimization" (Lecture Notes in Mathematics 1066, Springer, 1984); the bounds and the
constrained optimal values come from http://www.mat.univie.ac.at/~neum/glopt/bounds.html. A problem counts as
solved if the log relative error of ``2 * cost`` against the optimum is at least 4. Ceres tries three
starting points per problem: ``10**trial * x0`` for trial 0, 1 and 2 (projected onto the bounds).

Only the problems with finite bounds and a known constrained optimum are ported: 3, 4, 5, 7, 9, 11, 12, 14,
16 and 18 (Powell badly scaled, Brown badly scaled, Beale, helical valley, Gaussian, Gulf, Box three-dimensional,
Wood, Brown and Dennis, Biggs EXP6). The numbering is Ceres's, which is the paper's. Get them with
:func:`piazzi.benchmark.get_problem`, as ``"mgh.pb3"`` and so on.

Ceres Solver - A fast non-linear least squares minimizer
Copyright 2015 Google Inc. All rights reserved.
http://ceres-solver.org/

Redistribution and use in source and binary forms, with or without modification, are
permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this list of
  conditions and the following disclaimer.
* Redistributions in binary form must reproduce the above copyright notice, this list of
  conditions and the following disclaimer in the documentation and/or other materials
  provided with the distribution.
* Neither the name of Google Inc. nor the names of its contributors may be used to endorse
  or promote products derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS
OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE
GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED
AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED
OF THE POSSIBILITY OF SUCH DAMAGE.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from ._problem import BenchmarkProblem, Builder

REFERENCE = (
    "Moré, Garbow and Hillstrom, Testing unconstrained optimization software, ACM Trans. Math. Softw. 7 (1981); "
    "the bounds and the constrained optima are Gay's, as in Ceres Solver's examples/more_garbow_hillstrom.cc"
)


def p3(x):
    return torch.stack([10000.0 * x[0] * x[1] - 1.0, torch.exp(-x[0]) + torch.exp(-x[1]) - 1.0001])


def p4(x):
    return torch.stack([x[0] - 1000000.0, x[1] - 0.000002, x[0] * x[1] - 2.0])


def p5(x):
    return torch.stack([1.5 - x[0] * (1.0 - x[1]), 2.25 - x[0] * (1.0 - x[1] ** 2), 2.625 - x[0] * (1.0 - x[1] ** 3)])


def p7(x):
    theta = 0.5 / math.pi * torch.atan(x[1] / x[0]) + torch.where(
        x[0] > 0, torch.zeros_like(x[0]), torch.full_like(x[0], 0.5)
    )
    return torch.stack([10.0 * (x[2] - 10.0 * theta), 10.0 * (torch.sqrt(x[0] ** 2 + x[1] ** 2) - 1.0), x[2]])


GAUSS_Y = (0.0009, 0.0044, 0.0175, 0.0540, 0.1295, 0.2420, 0.3521, 0.3989, 0.3521, 0.2420, 0.1295, 0.0540, 0.0175)


def p9(x):
    y = x.new_tensor([*GAUSS_Y, 0.0044, 0.0009])
    t = (8.0 - torch.arange(0, 15, dtype=x.dtype, device=x.device) - 1.0) / 2.0
    return x[0] * torch.exp(-x[1] * (t - x[2]) ** 2 / 2.0) - y


def p11(x):
    i = torch.arange(1, 101, dtype=x.dtype, device=x.device)
    ti = i / 100.0
    yi = 25.0 + (-50.0 * torch.log(ti)) ** (2.0 / 3.0)
    return torch.exp(-(((yi * 100.0 * i) * x[1]).abs() ** x[2]) / x[0]) - ti


def p12(x):
    t = x.new_tensor([0.1, 0.2, 0.3])
    return torch.exp(-t * x[0]) - torch.exp(-t * x[1]) - x[2] * (torch.exp(-t) - torch.exp(-10.0 * t))


def p14(x):
    return torch.stack(
        [
            10.0 * (x[1] - x[0] ** 2),
            1.0 - x[0],
            math.sqrt(90.0) * (x[3] - x[2] ** 2),
            1.0 - x[2],
            math.sqrt(10.0) * (x[1] + x[3] - 2.0),
            1.0 / math.sqrt(10.0) * (x[1] - x[3]),
        ]
    )


def p16(x):
    t = (torch.arange(0, 20, dtype=x.dtype, device=x.device) + 1.0) / 5.0
    return (x[0] + t * x[1] - torch.exp(t)) ** 2 + (x[2] + x[3] * torch.sin(t) - torch.cos(t)) ** 2


def p18(x):
    t = 0.1 * (torch.arange(0, 13, dtype=x.dtype, device=x.device) + 1.0)
    y = torch.exp(-t) - 5.0 * torch.exp(-10.0 * t) + 3.0 * torch.exp(-4.0 * t)
    return x[2] * torch.exp(-t * x[0]) - x[3] * torch.exp(-t * x[1]) + x[5] * torch.exp(-t * x[4]) - y


@dataclass(frozen=True)
class _Spec:
    number: int
    title: str
    fun: Callable[[Tensor], Tensor]
    x0: list[float]
    lb: list[float]
    ub: list[float]
    optimal: float  # constrained optimum of 2 * cost = |r|^2, as Ceres lists it


SPECS = [
    _Spec(3, "Powell badly scaled", p3, [0.0, 1.0], [0.0, 1.0], [1.0, 9.0], 0.15125900e-9),
    _Spec(4, "Brown badly scaled", p4, [1.0, 1.0], [0.0, 0.00003], [1000000.0, 100.0], 0.78400000e3),
    _Spec(5, "Beale", p5, [1.0, 1.0], [0.6, 0.5], [10.0, 100.0], 0.0),
    _Spec(7, "Helical valley", p7, [-1.0, 0.0, 0.0], [-100.0, -1.0, -1.0], [0.8, 1.0, 1.0], 0.99042212),
    _Spec(9, "Gaussian", p9, [0.4, 1.0, 0.0], [0.398, 1.0, -0.5], [4.2, 2.0, 0.1], 0.11279300e-7),
    _Spec(
        11, "Gulf research and development", p11, [5.0, 2.5, 0.15], [1e-16, 0.0, 0.0], [10.0, 10.0, 10.0], 0.58281431e-4
    ),
    _Spec(12, "Box three-dimensional", p12, [0.0, 10.0, 20.0], [0.0, 5.0, 0.0], [2.0, 9.5, 20.0], 0.30998153e-5),
    _Spec(14, "Wood", p14, [-3.0, -1.0, -3.0, -1.0], [-100.0] * 4, [0.0, 10.0, 100.0, 100.0], 0.15567008e1),
    _Spec(
        16,
        "Brown and Dennis",
        p16,
        [25.0, 5.0, -5.0, -1.0],
        [-10.0, 0.0, -100.0, -20.0],
        [100.0, 15.0, 0.0, 0.2],
        0.88860479e5,
    ),
    _Spec(
        18,
        "Biggs EXP6",
        p18,
        [1.0, 2.0, 1.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [2.0, 8.0, 1.0, 7.0, 5.0, 5.0],
        0.53209865e-3,
    ),
]


def _build(spec: _Spec, dtype: torch.dtype, device: torch.device | str | None) -> BenchmarkProblem:
    def t(values: list[float]) -> Tensor:
        return torch.tensor(values, dtype=dtype, device=device)

    lb, ub = t(spec.lb), t(spec.ub)
    # Ceres's three starts, 10**trial * x0 for trial 0, 1 and 2, projected onto the bounds: x0 may lie outside them.
    starts = tuple(torch.minimum(torch.maximum(t(spec.x0) * 10.0**trial, lb), ub) for trial in range(3))
    return BenchmarkProblem(
        name=f"mgh.pb{spec.number}",
        title=spec.title,
        fun=spec.fun,
        starts=starts,
        bounds=(lb, ub),
        optimal_cost=spec.optimal / 2.0,
        reference=REFERENCE,
    )


def _builder(spec: _Spec) -> Builder:
    def build(dtype: torch.dtype, device: torch.device | str | None) -> BenchmarkProblem:
        return _build(spec, dtype, device)

    return build


BUILDERS: dict[str, Builder] = {f"mgh.pb{spec.number}": _builder(spec) for spec in SPECS}
