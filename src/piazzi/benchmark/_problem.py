"""The class that describes one benchmark problem."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from .._manifolds import Manifold
from .._residual_blocks import ResidualBlocks

# What a family registers for each problem: ``build(dtype, device, **parameters)``. The parameters are those of the
# problem, such as the dimension of a variable-size one; most problems have none.
Builder = Callable[..., "BenchmarkProblem"]


@dataclass(frozen=True, eq=False)
class BenchmarkProblem:
    r"""A nonlinear fitting problem for benchmarking, with its starting points and what is known of its solution.

    Build one with :func:`piazzi.benchmark.get_problem`. The tensors live on the device and have the dtype that
    were asked for there, and ``fun`` and ``scalar_fun`` work for any device and dtype of their argument.

    Attributes:
        name (str): The canonical name, ``"<family>.<problem>"``, for example ``"mgh.pb12"``.
        title (str): A human-readable title, for example ``"Box three-dimensional"``.
        fun (Callable or None): The residuals ``r(x)``, from a tensor of shape ``(n,)`` to a tensor of shape
            ``(m,)``. The cost is ``0.5 * r.square().sum()``. For a problem with a :attr:`manifold`, ``x`` is the
            ambient vector. ``None`` for a problem that has only a scalar objective.
        starts (tuple of Tensor): The starting points, each of shape ``(n,)``, the first being the standard one.
            The Moré-Garbow-Hillstrom problems have ``x0``, ``10 * x0`` and ``100 * x0`` (projected onto the
            bounds, as Ceres Solver does), the NIST problems NIST's start 1 and start 2.
        bounds (tuple of Tensor or None): The lower and upper bounds, each of shape ``(n,)``, or ``None`` for an
            unbounded problem.
        x_star (Tensor or None): The known minimiser, shape ``(n,)``, or ``None``: for the NIST problems, the
            certified parameters.
        optimal_cost (float or None): The known minimum of ``0.5 * r.square().sum()`` within the bounds, or
            ``None`` when it is not known.
        scalar_fun (Callable or None): The scalar objective to give to the minimisers that take no residuals, when
            it is not :math:`0.5 \|r\|^2`, like the Rosenbrock function of the literature (:math:`\|r\|^2`).
            Use :meth:`objective`, which falls back to the cost.
        canonical_form (Callable or None): Maps a parameter vector to a canonical representative of the solutions
            that are the same up to a permutation of the terms of the model (the NIST Lanczos and Gauss problems),
            for :meth:`parameter_digits`. ``None`` if the solution is unique.
        manifold (Manifold or None): The manifold of the parameters, for a problem solved on one (bundle
            adjustment), or ``None`` for plain vectors.
        blocks (ResidualBlocks or None): The residuals as blocks with sparse normal equations, which has the
            ``system`` and the ``value`` function that :func:`piazzi.least_squares_system` takes, or ``None``.
        metadata (dict): What else the family says about the problem: the NIST difficulty ``"level"`` and data
            ``"x"`` and ``"y"``, the sizes of a bundle adjustment, and so on. ``"parameters"`` holds the parameters
            of a problem that has some (the same name stands for every ``n`` of ``"scipy.rosen"``). A bundle
            adjustment, which has no certified minimum (``optimal_cost`` is ``None``), has the lowest cost known in
            ``"best_known_cost"``, or ``None`` until one is computed.
        reference (str): Where the problem, its bounds and its optimum come from.
    """

    name: str
    title: str
    fun: Callable[[Tensor], Tensor] | None
    starts: tuple[Tensor, ...]
    bounds: tuple[Tensor, Tensor] | None = None
    x_star: Tensor | None = None
    optimal_cost: float | None = None
    scalar_fun: Callable[[Tensor], Tensor] | None = None
    canonical_form: Callable[[Tensor], Tensor] | None = None
    manifold: Manifold | None = None
    blocks: ResidualBlocks | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    reference: str = ""

    def __post_init__(self):
        if self.fun is None and self.scalar_fun is None:
            raise ValueError(f"{self.name} has neither residuals nor a scalar objective")

    @property
    def family(self) -> str:
        """str: The family of the problem, the part of :attr:`name` before the first dot."""
        return self.name.split(".", 1)[0]

    @property
    def x0(self) -> torch.Tensor:
        """torch.Tensor: The standard starting point, ``starts[0]``, shape ``(n,)``."""
        return self.starts[0]

    @property
    def n(self) -> int:
        """int: The number of parameters."""
        return self.x0.numel()

    @property
    def is_least_squares(self) -> bool:
        """bool: Whether the problem has residuals (``fun``), for the least-squares solvers."""
        return self.fun is not None

    def objective(self, x: Tensor) -> Tensor:
        """Return the scalar objective at ``x``, for the solvers that take no residuals.

        This is ``scalar_fun`` if the problem has one, and the cost ``0.5 * r.square().sum()`` otherwise.

        Args:
            x (Tensor): The point, shape ``(n,)``.

        Returns:
            Tensor: The objective, a scalar.
        """
        if self.scalar_fun is not None:
            return self.scalar_fun(x)
        assert self.fun is not None  # __post_init__: one of the two is there
        return 0.5 * self.fun(x).square().sum()

    def log_relative_error(self, cost: float) -> float:
        """Return the number of correct digits of a cost, as Ceres Solver counts them.

        That is ``-log10(abs(2 * cost - 2 * optimal_cost) / (2 * optimal_cost))`` for a positive optimum, and with
        a divisor of 1 for an optimum of zero. Ceres counts a problem as solved at 4 digits or more.

        Args:
            cost (float): The cost ``0.5 * r.square().sum()`` that a solver reached.

        Returns:
            float: The number of correct digits, at most 300.

        Raises:
            ValueError: If the optimum of the problem is not known.
        """
        if self.optimal_cost is None:
            raise ValueError(f"the optimum of {self.name} is not known")
        optimum = 2.0 * self.optimal_cost
        return -math.log10(max(abs(2.0 * cost - optimum) / (optimum if optimum > 0 else 1.0), 1e-300))

    def parameter_digits(self, x: Tensor, max_digits: float = 11.0) -> float:
        """Return the number of correct digits of the least accurate parameter, as NIST StRD counts them.

        That is ``-log10`` of the largest relative error of ``x`` against :attr:`x_star` (the absolute error at an
        entry of :attr:`x_star` that is zero), after :attr:`canonical_form` has ordered the interchangeable terms of
        both. A diverged ``x`` (NaN or infinite) has 0 digits.

        Args:
            x (Tensor): The parameters that a solver found, shape ``(n,)``.
            max_digits (float, optional): The cap, NIST's precision in decimal digits. Default: ``11.0``

        Returns:
            float: The number of correct digits, between 0 and ``max_digits``.

        Raises:
            ValueError: If the minimiser of the problem is not known.
        """
        if self.x_star is None:
            raise ValueError(f"the minimiser of {self.name} is not known")
        x_star, x = self.x_star, x.detach().to(device=self.x_star.device, dtype=self.x_star.dtype)
        if self.canonical_form is not None:
            x_star, x = self.canonical_form(x_star), self.canonical_form(x)
        scale = torch.where(x_star == 0, torch.ones_like(x_star), x_star.abs())  # absolute error at a zero entry
        rel = ((x - x_star).abs() / scale).max().item()
        if not math.isfinite(rel):
            return 0.0
        return max_digits if rel == 0 else min(max_digits, -math.log10(rel))
