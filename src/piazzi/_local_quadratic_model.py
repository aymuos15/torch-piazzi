"""The local quadratic model of an objective at a point: what ``system(x)`` returns to the solvers."""

from __future__ import annotations

from functools import cache
from typing import Any

import torch

from ._common import detach_tree, transfer
from ._linear_solvers import LinearSolver, cg_solver, dense_solver
from ._sparse import all_finite, diagonal, is_sparse, matvec

__all__ = ["LocalQuadraticModel"]


class LocalQuadraticModel:
    """The quadratic model of an objective at one point: its loss, gradient and curvature.

    This is what ``system(x)`` gives :func:`piazzi.gauss_newton`, :func:`piazzi.dogleg` and
    :func:`piazzi.trf`: the loss ``F(x)``, its gradient ``g`` and a positive semi-definite curvature
    model ``H`` (usually ``J^T J`` for least squares), from which the solvers build the damped steps
    ``-(H + D) d = g``. A system may return a :class:`LocalQuadraticModel`, or the plain tuple
    ``(loss, g, H)`` (``(loss, g, H, aux)`` with ``has_aux=True``), which the solvers convert with
    :meth:`from_normal`; both mean the same except for memory: the solvers **copy** the tensors of a
    tuple, because a ``system`` may reuse its output buffers, but **keep** those of a model as they
    are. Return a model built with the constructor (which copies nothing) when ``system`` creates new
    tensors at every call, as the sparse ``H`` of a bundle adjustment does, and the solver saves a
    whole copy of ``H``; the tensors must then not be modified afterwards.

    The model only holds data: damping, line searches and trust regions belong to the solver. It
    offers what a solver needs from the curvature without caring whether ``H`` is dense or sparse:
    :meth:`diag` and :meth:`matvec`; the solvers also use private helpers that move the model to the solve
    device and dtype, check it for non-finite values and solve the damped system.

    Attributes:
        loss (Tensor): the loss at the point (a scalar tensor).
        g (Tensor): the gradient, of shape ``(n,)``.
        H (Tensor): the curvature model, of shape ``(n, n)``, dense or sparse (COO or CSR).
        aux (Any): the auxiliary output at the point (any tree of tensors), or ``None``.

    See Also:
        - :func:`piazzi.gauss_newton`: the solver that uses it, which documents ``system``.
    """

    __slots__ = ("H", "aux", "g", "loss")

    def __init__(self, loss: torch.Tensor, g: torch.Tensor, H: torch.Tensor, aux: Any = None):
        self.loss, self.g, self.H, self.aux = loss, g, H, aux

    @classmethod
    def from_normal(cls, loss: torch.Tensor, g: torch.Tensor, H: torch.Tensor, aux: Any = None) -> LocalQuadraticModel:
        """Make the model of pre-assembled normal equations, keeping its own copy of the data.

        The copies are detached: a ``system`` may write into the same output buffers at every call,
        while a solver keeps the model of the current point as it evaluates trial points.

        Args:
            loss (Tensor): the loss, a scalar tensor.
            g (Tensor): the gradient, of shape ``(n,)`` (or any shape with ``n`` entries).
            H (Tensor): the curvature model, of shape ``(n, n)``, dense or sparse.
            aux (Any, optional): an auxiliary output (any tree of tensors). Default: ``None``

        Returns:
            LocalQuadraticModel: the model, with ``g`` flattened to ``(n,)``.
        """
        return cls(loss.detach(), g.detach().reshape(-1).clone(), H.detach().clone(), detach_tree(aux))

    @classmethod
    def _from_system_output(cls, out: Any, has_aux: bool) -> LocalQuadraticModel:
        """Convert what a ``system`` returned: a model, which is kept as it is, or a tuple, which is copied.

        A returned model owns its tensors (see the class docstring): only detached views are taken, no
        copy. The tuple ``(loss, g, H[, aux])`` goes through :meth:`from_normal`, which copies.
        """
        if isinstance(out, LocalQuadraticModel):
            aux = detach_tree(out.aux) if has_aux else None
            return cls(out.loss.detach(), out.g.detach().reshape(-1), out.H.detach(), aux)
        if has_aux:
            loss, g, H, aux = out
        else:
            (loss, g, H), aux = out, None
        return cls.from_normal(loss, g, H, aux)

    def _to(self, device: str | torch.device, dtype: torch.dtype) -> LocalQuadraticModel:
        """The model on ``device`` in ``dtype`` (``g`` and ``H``; ``loss`` and ``aux`` stay where they are).

        Casts on the side that supports the wider dtype, so that nothing is ever created in float64
        on a device without it (MPS). Returns a model sharing the tensors that need no change.
        """
        return LocalQuadraticModel(
            self.loss, transfer(self.g, device, dtype), transfer(self.H, device, dtype), self.aux
        )

    def _is_finite(self) -> bool:
        """Whether every entry of ``g`` and ``H`` is finite (for a sparse ``H``, every stored value)."""
        return all_finite(self.g) and all_finite(self.H)

    def diag(self) -> torch.Tensor:
        """The diagonal of ``H``, of shape ``(n,)``."""
        return diagonal(self.H)

    def matvec(self, v: torch.Tensor) -> torch.Tensor:
        """``H @ v`` for a vector ``v`` of shape ``(n,)``."""
        return matvec(self.H, v)

    @property
    def _is_sparse(self) -> bool:
        """Whether ``H`` has a sparse layout."""
        return is_sparse(self.H)

    @property
    def capabilities(self) -> frozenset[str]:
        """The set of what this model gives a linear solver. It holds ``"H"``, the curvature matrix, dense or sparse."""
        return frozenset({"H"})

    def _solve(self, damping: torch.Tensor, linear_solver: LinearSolver | None = None) -> torch.Tensor:
        """The step ``d`` that solves ``(H + diag(damping)) d = -g``.

        The model chooses the algorithm unless ``linear_solver`` prescribes one: CG
        (:func:`piazzi.cg_solver`) for a sparse ``H``, :func:`piazzi.dense_solver` for a dense one. A
        solver whose ``requires`` attribute (a set of :attr:`capabilities`) names something this
        model cannot provide raises a :class:`ValueError` instead of running. The solve is never
        differentiated, so a custom solver cannot record a graph.

        The choice and the check are repeated on every call, which costs nothing measurable: a cached
        lookup and a comparison of two tiny sets take about 0.3 microseconds, against at least 10
        microseconds for the solve itself (about 1 ms for ``n = 441``). A nonlinear solver therefore
        passes its ``linear_solver`` on every call and need not select a strategy once per run.

        Args:
            damping (Tensor): diagonal damping of shape ``(n,)``, in the dtype and on the device of ``H``.
            linear_solver (LinearSolver, optional): ``solver(model, damping) -> d``, see
                :data:`piazzi.LinearSolver`. Default: ``None``, the model's own choice.

        Returns:
            Tensor: the step, of shape ``(n,)``.
        """
        solver = linear_solver if linear_solver is not None else _default_solver(self._is_sparse)
        missing = frozenset(getattr(solver, "requires", ())) - self.capabilities
        if missing:
            raise ValueError(
                f"the linear solver needs {sorted(missing)}, which this model does not provide "
                f"(it provides {sorted(self.capabilities)})"
            )
        with torch.no_grad():
            return solver(self, damping)


@cache
def _default_solver(sparse: bool) -> LinearSolver:
    return cg_solver() if sparse else dense_solver


def system_loss(out: Any) -> torch.Tensor:
    """The loss of what a ``system`` returned (a model, or a tuple whose first element is the loss)."""
    return out.loss if isinstance(out, LocalQuadraticModel) else out[0]
