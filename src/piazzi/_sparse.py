"""Operations on a curvature matrix ``H`` that is dense or sparse (COO, CSR or CSC)."""

from __future__ import annotations

import torch

__all__ = ["all_finite", "column_sq_norms", "diagonal", "entries", "is_sparse", "matvec", "scale_columns", "scale_rows"]


def is_sparse(H: torch.Tensor) -> bool:
    return H.layout != torch.strided


def entries(A: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The stored entries ``(rows, cols, values)`` of a sparse (COO, CSR or CSC) matrix, as they are stored.

    A COO tensor is not coalesced (a sort and a copy), so its duplicates are not summed, and a compressed one is
    not converted to COO: only its compressed indices (the rows of CSR, the columns of CSC) are expanded. Any
    other layout is converted to COO first.
    """
    if A.layout == torch.sparse_coo:
        rows, cols = A._indices()
        return rows, cols, A._values()
    if A.layout == torch.sparse_csr:
        ptr, stored, size = A.crow_indices(), A.col_indices(), A.shape[0]
    elif A.layout == torch.sparse_csc:
        ptr, stored, size = A.ccol_indices(), A.row_indices(), A.shape[1]
    else:  # an exotic layout (block formats, say): the generic conversion to COO
        return entries(A.to_sparse_coo())
    expanded = torch.repeat_interleave(torch.arange(size, device=A.device), ptr[1:] - ptr[:-1])
    stored = stored.long()  # CSR and CSC may store int32 indices; index_add_ and comparisons want int64
    return (expanded, stored, A.values()) if A.layout == torch.sparse_csr else (stored, expanded, A.values())


def diagonal(H: torch.Tensor) -> torch.Tensor:
    """Diagonal of a dense or sparse (COO, CSR or CSC) square matrix.

    The entries are read as stored (see :func:`entries`); ``index_add_`` sums the duplicates of an uncoalesced
    COO tensor, as ``H @ v`` does.
    """
    if not is_sparse(H):
        return H.diagonal()
    rows, cols, values = entries(H)
    on_diag = rows == cols
    out = torch.zeros(H.shape[0], dtype=H.dtype, device=H.device)
    return out.index_add_(0, rows[on_diag], values[on_diag])


def column_sq_norms(A: torch.Tensor) -> torch.Tensor:
    """The squared 2-norm of every column of a dense or sparse (COO, CSR or CSC) matrix, shape ``(n,)``."""
    if not is_sparse(A):
        return torch.einsum("ij,ij->j", A, A)  # a sum of squares without the (m, n) temporary of (A * A).sum(dim=0)
    if A.layout == torch.sparse_coo and not A.is_coalesced():
        A = A.coalesce()  # the square of a sum is not the sum of the squares of duplicates
    _, cols, values = entries(A)
    return torch.zeros(A.shape[1], dtype=A.dtype, device=A.device).index_add_(0, cols, values * values)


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


def scale_columns(A: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """``A @ diag(scale)`` for a dense or sparse matrix, ``scale`` a scalar or a vector with one entry per column.

    PyTorch multiplies a COO tensor by a broadcast dense one but not a CSR or CSC tensor, which are converted to COO
    first.
    """
    if is_sparse(A) and A.layout != torch.sparse_coo:
        A = A.to_sparse_coo()
    return A * scale


def scale_rows(A: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """``diag(scale) @ A`` for a dense or sparse matrix, ``scale`` a scalar or a vector with one entry per row."""
    if is_sparse(A) and A.layout != torch.sparse_coo:
        A = A.to_sparse_coo()
    return A * (scale[:, None] if scale.ndim else scale)
