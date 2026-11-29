"""Operations on a curvature matrix ``H`` that is dense or sparse (COO or CSR)."""

from __future__ import annotations

import torch

__all__ = ["all_finite", "diagonal", "is_sparse", "matvec"]


def is_sparse(H: torch.Tensor) -> bool:
    return H.layout != torch.strided


def diagonal(H: torch.Tensor) -> torch.Tensor:
    """Diagonal of a dense or sparse (COO or CSR) square matrix.

    The entries are read as stored: a COO tensor is not coalesced (a sort and a copy) and a CSR tensor is not
    converted to COO, only its row indices are uncompressed. ``index_add_`` sums the duplicates of an
    uncoalesced COO tensor, as ``H @ v`` does.
    """
    if not is_sparse(H):
        return H.diagonal()
    if H.layout == torch.sparse_coo:
        rows, cols = H._indices()  # as stored, without coalescing
        values = H._values()
    elif H.layout == torch.sparse_csr:
        cols, values = H.col_indices(), H.values()
        crow = H.crow_indices()
        rows = torch.repeat_interleave(torch.arange(H.shape[0], device=H.device), crow[1:] - crow[:-1])
    else:
        raise ValueError(f"unsupported sparse layout {H.layout}: use COO or CSR")
    on_diag = rows == cols
    out = torch.zeros(H.shape[0], dtype=H.dtype, device=H.device)
    return out.index_add_(0, rows[on_diag], values[on_diag])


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
