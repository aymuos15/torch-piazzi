"""The local quadratic model of an objective at a point: what ``system(x)`` returns to the solvers."""

from __future__ import annotations

from typing import Any

import torch

from ._common import detach_tree, transfer

__all__ = ["LocalQuadraticModel"]


class LocalQuadraticModel:
    """The quadratic model of an objective at one point: its loss, gradient and curvature.

    This is what ``system(x)`` gives :func:`piazzi.gauss_newton`, :func:`piazzi.dogleg` and
    :func:`piazzi.trf`: the loss ``F(x)``, its gradient ``g`` and a positive semi-definite curvature
    model ``H`` (usually ``J^T J`` for least squares), from which the solvers build the damped steps
    ``-(H + D) d = g``. A system may return a :class:`LocalQuadraticModel`, or the plain tuple
    ``(loss, g, H)`` (``(loss, g, H, aux)`` with ``has_aux=True``), which the solvers convert with
    :meth:`from_normal`; both mean the same.

    The model only holds data: damping, line searches and trust regions belong to the solver. It
    offers what a solver needs from the curvature without caring whether ``H`` is dense or sparse:
    :meth:`diag`, :meth:`matvec`, :meth:`is_finite` and :meth:`to`.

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
    def from_system_output(cls, out: Any, has_aux: bool) -> LocalQuadraticModel:
        """Convert what a ``system`` returned: a model, or the tuple ``(loss, g, H[, aux])``."""
        if isinstance(out, LocalQuadraticModel):
            return cls.from_normal(out.loss, out.g, out.H, out.aux if has_aux else None)
        if has_aux:
            loss, g, H, aux = out
        else:
            (loss, g, H), aux = out, None
        return cls.from_normal(loss, g, H, aux)

    def to(self, device: str | torch.device, dtype: torch.dtype) -> LocalQuadraticModel:
        """The model on ``device`` in ``dtype`` (``g`` and ``H``; ``loss`` and ``aux`` stay where they are).

        Casts on the side that supports the wider dtype, so that nothing is ever created in float64
        on a device without it (MPS). Returns a model sharing the tensors that need no change.
        """
        return LocalQuadraticModel(
            self.loss, transfer(self.g, device, dtype), transfer(self.H, device, dtype), self.aux
        )

    def is_finite(self) -> bool:
        """Whether every entry of ``g`` and ``H`` is finite (for a sparse ``H``, every stored value)."""
        return all_finite(self.g) and all_finite(self.H)

    def diag(self) -> torch.Tensor:
        """The diagonal of ``H``, of shape ``(n,)``."""
        return diagonal(self.H)

    def matvec(self, v: torch.Tensor) -> torch.Tensor:
        """``H @ v`` for a vector ``v`` of shape ``(n,)``."""
        return matvec(self.H, v)

    @property
    def is_sparse(self) -> bool:
        """Whether ``H`` has a sparse layout."""
        return is_sparse(self.H)


def all_finite(t: torch.Tensor) -> bool:
    """Whether every entry of a dense tensor, or every stored value of a sparse one, is finite."""
    values = t
    if is_sparse(t):
        values = t.coalesce().values() if t.layout == torch.sparse_coo else t.values()
    return bool(torch.isfinite(values).all())


def system_loss(out: Any) -> torch.Tensor:
    """The loss of what a ``system`` returned (a model, or a tuple whose first element is the loss)."""
    return out.loss if isinstance(out, LocalQuadraticModel) else out[0]


def is_sparse(H: torch.Tensor) -> bool:
    return H.layout != torch.strided


def diagonal(H: torch.Tensor) -> torch.Tensor:
    """Diagonal of a dense or sparse (COO/CSR) square matrix."""
    if not is_sparse(H):
        return H.diagonal()
    coo = (H if H.layout == torch.sparse_coo else H.to_sparse_coo()).coalesce()
    rows, cols = coo.indices()
    on_diag = rows == cols
    out = torch.zeros(H.shape[0], dtype=H.dtype, device=H.device)
    return out.index_add_(0, rows[on_diag], coo.values()[on_diag])


def matvec(H: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """``H @ v`` for a dense or sparse ``H`` and a vector ``v``."""
    return (H @ v[:, None])[:, 0] if is_sparse(H) else H @ v
