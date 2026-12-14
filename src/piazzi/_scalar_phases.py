"""What the vectorised phases of the scalar minimisers share.

:class:`ScalarPhases` is the base of :class:`piazzi._lbfgs.QuasiNewtonPhases` (L-BFGS and BFGS) and
:class:`piazzi._hzcg.ConjugateGradientPhases` (HZCG), each a :class:`piazzi._batch_driver.PhaseProgram`: the state that
every problem has (its point, loss and gradient, its counts and the lowest loss evaluated), the first evaluation and its
stops, the columns of the results, and the trial points.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from ._requests import FUN_GRAD
from ._tensors import lane, per_row

__all__ = ["ScalarPhases"]


class ScalarPhases:
    """The base of a scalar minimiser's vectorised phases, on a :class:`piazzi._batch_driver.BatchDriver`.

    The state is on the CPU, points and gradients in the dtype of ``x0`` (``x``, one flat point per row), losses and
    decisions in float64 (which holds the losses of any dtype, handed back in their own). A subclass implements
    ``requests``, ``receive`` and ``receive_gradients``, and takes the first evaluation with :meth:`_first_evaluation`.
    """

    def __init__(self, driver, x: torch.Tensor, *, manifold):
        self.driver, self.manifold = driver, manifold
        batch, dtype = x.shape[0], x.dtype
        self.n = x.shape[1] if manifold is None else manifold.tangent_size(x[0])
        self.eps = torch.finfo(dtype).eps
        self.everyone = driver.rows(torch.arange(batch))
        self.loss_dtype = torch.float64  # the dtype of the losses, set by the first reply
        self.x, self.f = x, torch.zeros(batch, dtype=torch.float64)
        self.g = torch.zeros(batch, self.n, dtype=dtype)
        self.n_fun_grad, self.n_fun = torch.zeros(batch, dtype=torch.long), torch.zeros(batch, dtype=torch.long)
        self.best_val = torch.full((batch,), math.inf, dtype=torch.float64)
        self.best_loss = torch.full((batch,), math.nan, dtype=torch.float64)
        self.best_x = x.clone()

    def start(self):
        return [(FUN_GRAD, self.everyone, self.x)]

    def columns(self) -> dict[str, Any]:
        none = ~torch.isfinite(self.best_val)
        batch = self.x.shape[0]
        return {
            "x": self.x.clone(),
            "fun": self.f.to(self.loss_dtype),
            "aux": [None] * batch,
            "n_iter": self.driver.n_iter,
            "n_fun_grad": self.n_fun_grad,
            "n_fun": self.n_fun,
            "n_system": torch.zeros(batch, dtype=torch.long),
            "converged": self.driver.converged,
            "message": self.driver.messages,
            "n_linear_iter": torch.zeros(batch, dtype=torch.long),
            "recorded_best_x": self.best_x.masked_fill(none[:, None], math.nan),
            "recorded_best_fun": self.best_loss.masked_fill(none, math.nan).to(self.loss_dtype),
        }

    def _first_evaluation(self, rows, reply) -> tuple[Any, torch.Tensor, torch.Tensor]:
        """The value and gradient at ``x0``, kept and counted, and the stops there.

        The run ends at ``x0`` on a non-finite loss, or with no free parameters. Returns the rows that go on, with their
        losses (in float64) and gradients.
        """
        self.loss_dtype = reply.loss.dtype
        f, g = lane(reply.loss), reply.g
        rows.put(self.f, f)
        rows.put(self.g, g)
        self._record(rows, rows.take(self.x), f)
        self.n_fun_grad[rows.idx] += 1
        bad = ~torch.isfinite(f)
        self.driver.finish(rows.where(bad), False, "objective is not finite at x0", 0)
        going = ~bad
        if self.n == 0:
            self.driver.finish(rows.where(going), True, "no free parameters", 0)
            going = torch.zeros_like(going)
        return rows.keep(going, f, g)

    def _record(self, rows, points: torch.Tensor, losses: torch.Tensor) -> None:
        """Note evaluations: the lowest finite loss of each problem and its point, the earliest on ties."""
        lower = torch.isfinite(losses) & (losses < rows.take(self.best_val))
        if bool(lower.any()):
            better = rows.where(lower)
            better.put(self.best_val, losses[lower])
            better.put(self.best_loss, losses[lower])
            better.put(self.best_x, points[lower])

    def _retract(self, x: torch.Tensor, t: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        """Each row's point ``x`` moved by ``t d`` (``t`` in float64, one per row): a single run's ``t * d``."""
        step = per_row(t, d) * d
        return x + step if self.manifold is None else self.manifold.plus(x, step).reshape(x.shape)
