"""Robust loss functions for least squares, following ``scipy.optimize.least_squares``.

A loss ``rho(z)`` is applied to the scaled squared residuals ``z = (r / C)^2``, where
``C = f_scale``, and the cost is ``F = 0.5 * sum(C^2 * rho(z))``. Built-in losses:

- ``"linear"``: ``rho(z) = z`` (ordinary least squares).
- ``"huber"``: ``rho(z) = z`` if ``z <= 1``, else ``2 * sqrt(z) - 1``.
- ``"soft_l1"``: ``rho(z) = 2 * (sqrt(1 + z) - 1)``.
- ``"cauchy"``: ``rho(z) = log(1 + z)``.
- ``"arctan"``: ``rho(z) = arctan(z)``.

A callable ``loss(z) -> rho(z)`` (elementwise, written in PyTorch) can be used too; its
first and second derivatives come from autograd.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

__all__ = ["LOSSES", "robust_cost", "robust_weights"]

# Each built-in returns (rho, rho', rho'') evaluated at z. The derivatives are closed form,
# so evaluating the normal equations needs no autograd.


def _linear(z):
    return z, torch.ones_like(z), torch.zeros_like(z)


def _huber(z):
    inlier = z <= 1
    zc = z.clamp(min=1)  # keeps the outlier branch finite where it is not selected
    rho = torch.where(inlier, z, 2 * zc.sqrt() - 1)
    d1 = torch.where(inlier, torch.ones_like(z), zc.rsqrt())
    d2 = torch.where(inlier, torch.zeros_like(z), -0.5 * zc**-1.5)
    return rho, d1, d2


def _soft_l1(z):
    t = 1 + z
    # 2 * (sqrt(t) - 1), written without the cancellation that rounds small costs to zero in float32.
    return 2 * z / (t.sqrt() + 1), t.rsqrt(), -0.5 * t**-1.5


def _cauchy(z):
    t = 1 + z
    return torch.log1p(z), 1 / t, -1 / t**2


def _arctan(z):
    t = 1 + z**2
    return torch.arctan(z), 1 / t, -2 * z / t**2


#: The built-in robust losses by name: ``"linear"``, ``"huber"``, ``"soft_l1"``, ``"cauchy"`` and
#: ``"arctan"``, as in :func:`scipy.optimize.least_squares`. Each maps ``z`` to
#: ``(rho(z), rho'(z), rho''(z))`` in closed form, so the normal equations need no autograd.
LOSSES: dict[str, Callable] = {
    "linear": _linear,
    "huber": _huber,
    "soft_l1": _soft_l1,
    "cauchy": _cauchy,
    "arctan": _arctan,
}

Loss = str | Callable[[torch.Tensor], torch.Tensor]


def check_loss(loss: Loss, f_scale: float, *, curvature: str | None) -> None:
    # curvature has no default: a caller with a `curvature` argument must pass it to have it checked, and one
    # without passes None explicitly.
    if not callable(loss) and loss not in LOSSES:
        raise ValueError(f"loss must be one of {sorted(LOSSES)} or a callable, got {loss!r}")
    if not f_scale > 0:
        raise ValueError(f"f_scale must be positive, got {f_scale!r}")
    if curvature is not None and curvature not in ("irls", "scipy"):
        raise ValueError(f"curvature must be 'irls' or 'scipy', got {curvature!r}")


def rho_and_derivatives(z: torch.Tensor, loss: Loss) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(rho(z), rho'(z), rho''(z))``; for a callable loss the derivatives come from autograd."""
    if not callable(loss):
        return LOSSES[loss](z)
    zg = z.detach().requires_grad_(True)
    with torch.enable_grad():
        rho = loss(zg)
        (d1,) = torch.autograd.grad(rho.sum(), zg, create_graph=True)
        if d1.requires_grad:
            (d2,) = torch.autograd.grad(d1.sum(), zg, allow_unused=True)
        else:
            d2 = None
    d2 = torch.zeros_like(z) if d2 is None else d2
    return rho.detach(), d1.detach(), d2.detach()


def robust_cost(r: torch.Tensor, loss: Loss = "linear", f_scale: float = 1.0) -> torch.Tensor:
    """Robust least-squares cost ``0.5 * sum(f_scale^2 * rho((r / f_scale)^2))``.

    This is the cost that :func:`piazzi.least_squares` minimises, written so that autograd
    can differentiate it. Use it with :func:`piazzi.minimize` or
    :func:`piazzi.lbfgs` to minimise the same cost without a Jacobian.

    Args:
        r (Tensor): residuals, of any shape.
        loss (str or Callable, optional): a name from :data:`piazzi.LOSSES`, or a callable
            ``rho(z)`` written in PyTorch and applied elementwise. Default: ``"linear"``
        f_scale (float, optional): soft margin between inlier and outlier residuals, in the
            units of ``r``. Default: ``1.0``

    Returns:
        Tensor: the cost, a scalar tensor.

    Example::

        >>> r = torch.tensor([0.1, -0.2, 3.0])
        >>> piazzi.robust_cost(r)
        tensor(4.5250)
        >>> piazzi.robust_cost(r, loss="huber", f_scale=0.5)
        tensor(1.4000)
    """
    check_loss(loss, f_scale, curvature=None)
    return robust_cost_rows(r.reshape(-1), loss, f_scale)


def robust_cost_rows(r: torch.Tensor, loss: Loss, f_scale: float) -> torch.Tensor:
    """:func:`robust_cost` of each row of ``r`` (its last dimension), without checking ``loss``.

    For residuals of shape ``(m,)`` a scalar, as :func:`robust_cost` gives (which calls it on the flattened residuals),
    and for a batch of shape ``(k, m)`` one cost per row, as a batched least-squares run needs.
    """
    z = (r / f_scale) ** 2
    rho = loss(z) if callable(loss) else LOSSES[loss](z)[0]
    return 0.5 * f_scale**2 * rho.sum(-1)


def robust_weights(
    r: torch.Tensor, loss: Loss = "linear", f_scale: float = 1.0, curvature: str = "irls"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply a robust loss to residuals, as a weighted least-squares problem.

    For a robust loss the gradient of ``0.5 * sum(f_scale^2 * rho((r / f_scale)^2))`` is ``J^T (rho' * r)`` and its
    curvature model is ``J^T diag(w) J``, with weights ``w`` set by ``curvature`` (see
    :func:`piazzi.residual_model`). This function returns the weighted pair that gives both as plain least squares
    (Ceres Solver's corrector): with ``r_w`` and ``J_w = J_scale[:, None] * J``, the gradient is ``J_w^T r_w`` and the
    curvature model ``J_w^T J_w``. A fused kernel that computes ``J^T r`` and ``J^T J`` without a Jacobian can
    multiply its per-residual contributions by ``J_scale`` and ``r_w`` instead, or pass the weighted pair to
    :meth:`piazzi.LocalQuadraticModel.from_jacobian`.

    Args:
        r (Tensor): residuals, of any shape (flattened to ``(m,)``).
        loss (str or Callable, optional): a name from :data:`piazzi.LOSSES`, or a callable ``rho(z)`` written in
            PyTorch and applied elementwise. Default: ``"linear"``
        f_scale (float, optional): soft margin between inlier and outlier residuals, in the units of ``r``.
            Default: ``1.0``
        curvature (str, optional): ``"irls"`` (``w = rho'``) or ``"scipy"`` (``w = max(rho' + 2 * rho'' * z, eps)``),
            as in :func:`piazzi.residual_model`. Default: ``"irls"``

    Returns:
        tuple of Tensor: ``(cost, r_w, J_scale)``: the robust cost (a scalar), the weighted residuals of shape
        ``(m,)`` and the row weights ``sqrt(w)`` of shape ``(m,)``. For ``loss="linear"`` they are ``0.5 * ||r||^2``,
        ``r`` and ones.

    Raises:
        ValueError: with ``curvature="irls"`` for a loss whose derivative ``rho'`` is negative somewhere, since a
            weighted least-squares problem has non-negative weights (``curvature="scipy"`` clamps its weights, and
            :func:`piazzi.residual_model` forms the normal equations directly in that case).

    Example::

        >>> r = torch.tensor([0.1, -0.2, 3.0])
        >>> cost, r_w, J_scale = piazzi.robust_weights(r, loss="huber", f_scale=0.5)
        >>> round(cost.item(), 4), [round(v, 3) for v in J_scale.tolist()]
        (1.4, [1.0, 1.0, 0.408])
    """
    r = r.reshape(-1)
    if loss == "linear":
        check_loss(loss, f_scale, curvature=curvature)
        return 0.5 * torch.dot(r, r), r, torch.ones_like(r)
    cost, d1, w = robust_terms(r, loss, f_scale, curvature)
    if curvature == "irls" and bool((w < 0).any()):
        raise ValueError(
            "robust_weights needs rho'(z) >= 0 with curvature='irls' (a weighted least-squares problem has "
            "non-negative weights), but this loss has a negative derivative; use curvature='scipy', or give the "
            "gradient J^T (rho' * r) and the curvature J^T diag(w) J yourself"
        )
    sqrt_w = w.sqrt()
    # J_w^T J_w = J^T diag(w) J and J_w^T r_w = J^T (rho' * r). With the irls weights (w = rho') r_w = sqrt(w) * r;
    # otherwise w is at least eps, so the division is safe (and rho' may be negative: the gradient keeps its sign).
    return cost, (sqrt_w * r if curvature == "irls" else d1 * r / sqrt_w), sqrt_w


def robust_terms(
    r: torch.Tensor, loss: Loss, f_scale: float, curvature: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The cost, ``rho'(z)`` and the curvature weights ``w`` of a robust loss for residuals ``r`` of shape ``(m,)``.

    ``rho'`` weights the gradient ``J^T (rho' * r)`` and ``w`` the curvature ``J^T diag(w) J``, as in
    :func:`robust_weights`, which builds the weighted pair from them. For a batch of residuals of shape ``(k, m)``, the
    cost is one per row (of shape ``(k,)``), as a batched least-squares run needs.
    """
    check_loss(loss, f_scale, curvature=curvature)
    z = (r / f_scale) ** 2
    rho, d1, d2 = rho_and_derivatives(z, loss)
    cost = 0.5 * f_scale**2 * rho.sum(-1)
    w = d1 if curvature == "irls" else (d1 + 2 * d2 * z).clamp(min=torch.finfo(r.dtype).eps)
    return cost, d1, w
