"""The local quadratic model of an objective at a point: what ``system(x)`` returns to the solvers."""

from __future__ import annotations

from functools import cache
from typing import Any

import torch

from ._common import detach_tree, transfer
from ._linear_solvers import LinearSolver, cg_solver, dense_solver
from ._sparse import all_finite, column_sq_norms, diagonal, is_sparse, matvec, scale_columns, scale_rows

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

    A least-squares problem can instead give the Jacobian, with :meth:`from_jacobian`: the model then
    holds the (weighted) residuals ``r`` of shape ``(m,)`` and ``J`` of shape ``(m, n)``, so that
    ``g = J^T r`` and ``H = J^T J``, and ``H`` is only formed if something asks for it. That is what a
    linear solver that works on ``J`` (:func:`piazzi.qr_solver`) needs, which avoids squaring the
    condition number.

    The model only holds data: damping, line searches and trust regions belong to the solver. It
    offers what a solver needs from the curvature without caring how it is stored: :meth:`diag` and
    :meth:`matvec`; the solvers also use private helpers that move the model to the solve device and
    dtype, check it for non-finite values and solve the damped system.

    Attributes:
        loss (Tensor): the loss at the point (a scalar tensor).
        g (Tensor): the gradient, of shape ``(n,)``.
        H (Tensor): the curvature model, of shape ``(n, n)``, dense or sparse (COO, CSR or CSC). For a
            model made by :meth:`from_jacobian`, ``J^T J``, formed the first time it is read.
        J (Tensor): the Jacobian, of shape ``(m, n)``, dense or sparse, or ``None`` for a model that has only ``H``.
        r (Tensor): the residuals, of shape ``(m,)``, or ``None`` for a model that has only ``H``.
        aux (Any): the auxiliary output at the point (any tree of tensors), or ``None``.

    See Also:
        - :func:`piazzi.gauss_newton`: the solver that uses it, which documents ``system``.
    """

    __slots__ = ("J", "_H", "_cache", "aux", "g", "loss", "r")

    def __init__(self, loss: torch.Tensor, g: torch.Tensor, H: torch.Tensor | None, aux: Any = None):
        self.loss, self.g, self._H, self.aux = loss, g, H, aux
        self.J: torch.Tensor | None = None
        self.r: torch.Tensor | None = None
        self._cache: dict[str, Any] = {}  # what a linear solver keeps from one solve of this model to the next

    @property
    def H(self) -> torch.Tensor:
        if self._H is None:
            assert self.J is not None  # a model without H has a Jacobian
            if is_sparse(self.J):
                # sparse @ sparse: COO only (CSR is not implemented on the CPU), and no transpose of a CSR tensor
                J = self.J if self.J.layout == torch.sparse_coo else self.J.to_sparse_coo()
                self._H = J.T @ J
            else:
                self._H = self.J.T @ self.J
        return self._H

    @classmethod
    def from_jacobian(
        cls, loss: torch.Tensor, r: torch.Tensor, J: torch.Tensor, aux: Any = None
    ) -> LocalQuadraticModel:
        """Make the model of a least-squares problem from its residuals and Jacobian.

        ``g = J^T r`` is computed here; ``H = J^T J`` is only formed if a solver reads it. Nothing is
        copied: the model keeps ``r`` and ``J`` (see the class docstring on ownership). For a robust loss
        pass the weighted pair, ``sqrt(w) * J`` and the residuals that go with it, so that ``g = J^T r``
        and ``H = J^T J`` are the gradient and curvature model that you want.

        Args:
            loss (Tensor): the loss, a scalar tensor.
            r (Tensor): the residuals, of shape ``(m,)`` (or any shape with ``m`` entries).
            J (Tensor): the Jacobian of the residuals, of shape ``(m, n)``, dense or sparse (COO, CSR or CSC).
                A sparse ``J`` gives a sparse ``H``; only a solver that works on ``J`` through products
                (:func:`piazzi.lsmr_solver`) never forms it.
            aux (Any, optional): an auxiliary output (any tree of tensors). Default: ``None``

        Returns:
            LocalQuadraticModel: the model, with capabilities ``"J"`` and ``"H"``.
        """
        if is_sparse(J) and J.layout not in (torch.sparse_coo, torch.sparse_csr, torch.sparse_csc):
            raise ValueError(f"from_jacobian needs a dense, COO, CSR or CSC J, got {J.layout}")
        r = r.detach().reshape(-1)
        J = J.detach()
        model = cls(loss.detach(), torch.adjoint(J).matmul(r), None, detach_tree(aux))
        model.J, model.r = J, r
        return model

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
    def _from_system_output(cls, out: Any, has_aux: bool, copy: bool = True) -> LocalQuadraticModel:
        """Convert what a ``system`` returned: a model, which is kept as it is, or a tuple, which is copied.

        A returned model owns its tensors (see the class docstring): only detached views are taken, no
        copy. The tuple ``(loss, g, H[, aux])`` goes through :meth:`from_normal`, which copies, unless ``copy`` is
        false (for a caller that makes new tensors from it at once).
        """
        if isinstance(out, LocalQuadraticModel):
            aux = detach_tree(out.aux) if has_aux else None
            # H is not read here: a Jacobian model only forms it if a solver asks for it.
            model = cls(out.loss.detach(), out.g.detach().reshape(-1), None if out._H is None else out._H.detach(), aux)
            if out.J is not None and out.r is not None:
                model.J, model.r = out.J.detach(), out.r.detach()
            return model
        if has_aux:
            loss, g, H, aux = out
        else:
            (loss, g, H), aux = out, None
        if not copy:
            return cls(loss.detach(), g.detach().reshape(-1), H.detach(), detach_tree(aux))
        return cls.from_normal(loss, g, H, aux)

    def _to(self, device: str | torch.device, dtype: torch.dtype) -> LocalQuadraticModel:
        """The model on ``device`` in ``dtype`` (``g`` and ``H``; ``loss`` and ``aux`` stay where they are).

        Casts on the side that supports the wider dtype, so that nothing is ever created in float64
        on a device without it (MPS). Returns a model sharing the tensors that need no change.
        """
        model = LocalQuadraticModel(
            self.loss,
            transfer(self.g, device, dtype),
            None if self._H is None else transfer(self._H, device, dtype),
            self.aux,
        )
        if self.J is not None and self.r is not None:
            model.J, model.r = transfer(self.J, device, dtype), transfer(self.r, device, dtype)
        return model

    def _scaled(self, scale: torch.Tensor) -> LocalQuadraticModel:
        """The model in the variables ``y`` with ``x = scale * y``: ``g`` and the columns of ``J`` times ``scale``.

        ``H`` becomes ``diag(scale) H diag(scale)``. ``scale`` is a scalar or a vector with one entry per
        variable. New tensors are made, nothing is modified.
        """
        g = self.g * scale
        if self.J is not None and self.r is not None:
            model = LocalQuadraticModel(self.loss, g, None, self.aux)
            model.J, model.r = scale_columns(self.J, scale), self.r
            return model
        return LocalQuadraticModel(self.loss, g, scale_columns(scale_rows(self.H, scale), scale), self.aux)

    def _as_normal(self) -> LocalQuadraticModel:
        """The same model with only ``g`` and ``H``: ``H`` is formed, ``J`` and ``r`` are let go.

        For a solver that only needs the normal equations, so that a large Jacobian does not outlive
        the assembly of ``H``.
        """
        return self if self.J is None else LocalQuadraticModel(self.loss, self.g, self.H, self.aux)

    def _is_finite(self) -> bool:
        """Whether every entry of ``g`` and of ``H`` is finite, or of ``J`` if ``H`` has not been formed."""
        curvature = self._H if self._H is not None else self.J
        assert curvature is not None
        return all_finite(self.g) and all_finite(curvature)

    def diag(self) -> torch.Tensor:
        """The diagonal of ``H``, of shape ``(n,)``.

        For a Jacobian model whose ``H`` is not formed, it is the squared column norms of ``J``.
        """
        if self._H is None:
            assert self.J is not None
            # A pass over J, read several times per iteration: kept with the model.
            if "diag" not in self._cache:
                self._cache["diag"] = column_sq_norms(self.J)
            return self._cache["diag"]
        return diagonal(self._H)

    def matvec(self, v: torch.Tensor) -> torch.Tensor:
        """``H @ v`` for a vector ``v`` of shape ``(n,)``.

        For a Jacobian model whose ``H`` is not formed, it is ``J^T (J v)``.
        """
        if self._H is None:
            assert self.J is not None
            return torch.adjoint(self.J).matmul(self.J.matmul(v))
        return matvec(self._H, v)

    @property
    def _is_sparse(self) -> bool:
        """Whether ``H`` has a sparse layout."""
        return self._H is not None and is_sparse(self._H)

    @property
    def capabilities(self) -> frozenset[str]:
        """What this model gives a linear solver, as a set.

        Always ``"H"`` (the curvature matrix, formed if need be). A Jacobian model also gives ``"J"`` (products with
        the Jacobian and its transpose), and ``"J_dense"`` when the Jacobian is a dense matrix.
        """
        if self.J is None:
            return frozenset({"H"})
        return frozenset({"H", "J"} if is_sparse(self.J) else {"H", "J", "J_dense"})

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
