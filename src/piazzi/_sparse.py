"""Operations on a curvature matrix ``H`` that is dense or sparse (COO, CSR or CSC)."""

from __future__ import annotations

import torch

__all__ = ["all_finite", "diagonal", "is_sparse", "matvec"]


def is_sparse(H: torch.Tensor) -> bool:
    return H.layout != torch.strided


def diagonal(H: torch.Tensor) -> torch.Tensor:
    """Diagonal of a dense or sparse (COO, CSR or CSC) square matrix.

    A sparse matrix that is not COO is converted to it, which holds the entries once and in order. The COO
    entries are read as stored, without coalescing (a sort and a copy); ``index_add_`` sums the duplicates
    of an uncoalesced tensor, as ``H @ v`` does.
    """
    if not is_sparse(H):
        return H.diagonal()
    coo = H if H.layout == torch.sparse_coo else H.to_sparse_coo()
    rows, cols = coo._indices()
    on_diag = rows == cols
    out = torch.zeros(H.shape[0], dtype=H.dtype, device=H.device)
    return out.index_add_(0, rows[on_diag], coo._values()[on_diag])


def matvec(H: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """``H @ v`` for a dense or sparse ``H`` and a vector ``v``."""
    return (H @ v[:, None])[:, 0] if is_sparse(H) else H @ v


def all_finite(t: torch.Tensor) -> bool:
    """Whether every entry of a dense tensor, or every stored value of a sparse one, is finite."""
    if not is_sparse(t):
        return bool(torch.isfinite(t).all())
    # The stored values, as they are: a COO tensor is not coalesced (a sort and a copy) to look at them.
    values = t._values() if t.layout == torch.sparse_coo else t.values()
    return bool(torch.isfinite(values).all())
