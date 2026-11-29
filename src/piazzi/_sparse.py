"""Operations on a curvature matrix ``H`` that is dense or sparse (COO or CSR)."""

from __future__ import annotations

import torch

__all__ = ["all_finite", "diagonal", "is_sparse", "matvec"]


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


def all_finite(t: torch.Tensor) -> bool:
    """Whether every entry of a dense tensor, or every stored value of a sparse one, is finite."""
    values = t
    if is_sparse(t):
        values = t.coalesce().values() if t.layout == torch.sparse_coo else t.values()
    return bool(torch.isfinite(values).all())
