"""Hager-Zhang nonlinear conjugate gradients."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Literal

import torch

from ._common import (
    Callback,
    IterationInfo,
    OptimizeResult,
    check_tolerances,
    check_x0,
    detach_tree,
    function_change_small,
    gradient_small,
    relative_step_small,
    retract,
    split_aux,
)
from ._line_search import hager_zhang_search, wolfe_search
from ._manifolds import Manifold, XScale, scaled_manifold
from ._progress import with_progress

__all__ = ["hzcg"]

# Hager-Zhang's psi_2: try twice the previous accepted length before the next search.
STEP_GROWTH = 2.0


def _snapshot(aux):
    """Copy a detached tree of tensors at an objective or reporting boundary."""
    if isinstance(aux, torch.Tensor):
        return aux.clone()
    if isinstance(aux, dict):
        return {k: _snapshot(v) for k, v in aux.items()}
    if isinstance(aux, (list, tuple)):
        return type(aux)(_snapshot(v) for v in aux)
    return aux


def _direction(g: torch.Tensor, g_new: torch.Tensor, d: torch.Tensor, eta: float) -> tuple[torch.Tensor, bool]:
    """The safeguarded Hager-Zhang direction, or steepest descent after a degenerate update.

    Hager and Zhang (2006), Algorithm 851, equations (1.3)-(1.5): the original
    coefficient with the factor 2, rather than the later limited-memory generalisation.
    """
    y = g_new - g
    dy = torch.dot(d, y).item()
    d_norm, y_norm = torch.linalg.vector_norm(d).item(), torch.linalg.vector_norm(y).item()
    eps = torch.finfo(g.dtype).eps
    if not math.isfinite(dy) or dy <= eps * d_norm * y_norm:
        return -g_new, False
    lower_den = d_norm * min(eta, torch.linalg.vector_norm(g).item())
    if not lower_den > 0:
        return -g_new, False
    beta = (torch.dot(y, g_new).item() - 2 * (torch.dot(y, y).item() / dy) * torch.dot(d, g_new).item()) / dy
    beta = max(beta, -1.0 / lower_den)
    if not math.isfinite(beta):
        return -g_new, False
    candidate = -g_new + beta * d
    slope = torch.dot(g_new, candidate).item()
    scale = torch.linalg.vector_norm(g_new).item() * torch.linalg.vector_norm(candidate).item()
    if not math.isfinite(slope) or slope >= -eps * scale:
        return -g_new, False
    return candidate, beta != 0


def hzcg(
    fun: Callable,
    x0: torch.Tensor,
    *,
    has_aux: bool = False,
    manifold: Manifold | None = None,
    x_scale: XScale | None = None,
    max_iter: int = 100,
    lr: float = 1.0,
    eta: float = 0.01,
    line_search: Literal["hager_zhang", "strong_wolfe"] = "hager_zhang",
    c1: float = 1e-4,
    c2: float = 0.9,
    hz_epsilon: float = 1e-6,
    max_backtracks: int = 20,
    max_step: float = 1.0,
    ftol: float = 0.0,
    gtol: float = 1e-5,
    xtol: float = 0.0,
    callback: Callback | None = None,
    verbose: bool | int = False,
) -> OptimizeResult:
    """Minimise a scalar function with Hager-Zhang nonlinear conjugate gradients.

    The original safeguarded update of Hager and Zhang (2006), Algorithm 851:
    ``d_new = -g_new + beta * d``, with ``y = g_new - g`` and
    ``beta = max((y - 2 * d * (y^T y) / (d^T y))^T g_new / (d^T y),
    -1 / (norm(d) * min(eta, norm(g))))``. A degenerate curvature denominator or
    a non-descent direction restarts from steepest descent. The method keeps a
    fixed number of vectors between iterations, without a Hessian or curvature
    history. Including the line search's bounded trial cache, storage is
    ``O(n * (max_backtracks + 1))``.

    Every trial evaluates value and gradient together, counted in ``n_fun_grad``;
    ``n_fun`` and ``n_system`` are zero. The accepted evaluation starts the next
    iteration. Repeated points within a search and its steepest-descent retry reuse
    their evaluations, including the current point. A failed conjugate-direction
    search leaves the iterate unchanged and retries with steepest descent on the
    next iteration. A failed steepest-descent search stops with ``converged=False``
    and ``line search failed``.

    The default Hager-Zhang search accepts Wolfe or approximate Wolfe conditions;
    an accepted loss may rise by at most ``hz_epsilon * abs(loss)``.
    ``hz_epsilon=0`` makes it monotone. Strong Wolfe is monotone too. Both searches
    may return a finite Armijo-only step when their budget is spent or the step
    cap is reached; the direction update still checks descent.

    The default stopping rule is the gradient max-norm, ``gtol``: a conjugate
    direction's length is not an estimate of distance to a minimiser. A zero
    gradient always stops successfully. Optional ``ftol`` and ``xtol`` apply to
    accepted steps; these are user-specified criteria, not evidence that a short
    capped or backtracked step estimates that distance. A failed search or an
    unchanged point never establishes convergence on its own. Non-finite trial
    values or gradients are never accepted.

    Args:
        fun (Callable): ``fun(x) -> loss`` or, with ``has_aux=True``,
            ``(loss, aux)``. The loss is a differentiable scalar tensor and
            ``x`` has the shape of ``x0``.
        x0 (Tensor): starting point, of any shape; flattened internally.

    Keyword Args:
        has_aux (bool, optional): whether the objective returns auxiliary output,
            a tree of tensors returned detached and copied. Default: ``False``
        manifold (Manifold, optional): differentiate in tangent coordinates and
            apply steps with ``manifold.plus``. As in :func:`piazzi.lbfgs`,
            successive gradients and directions use the same coordinate
            convention without vector transport; this is not a general
            Riemannian conjugate-gradient method. Default: ``None``
        x_scale (float or Tensor, optional): positive characteristic scale, a scalar
            or shape ``(n,)`` with one entry per variable (per tangent coordinate
            with a manifold). Gradients and ``max_step`` use these scaled coordinates; the objective, callbacks
            and result see the original coordinates. Default: ``None``
        max_iter (int, optional): maximum iterations, including rejected searches.
            Default: ``100``
        lr (float, optional): positive finite initial line-search length, scaled
            by ``min(1, 1 / norm(g, 1))`` at the start or a restart. Later searches
            start at twice the last accepted length, capped by ``max_step``.
            Default: ``1.0``
        eta (float, optional): positive finite parameter of the original
            Hager-Zhang lower safeguard on ``beta``. Default: ``0.01``
        line_search (str, optional): ``"hager_zhang"`` or ``"strong_wolfe"``;
            see :func:`piazzi.lbfgs` for the searches. Default: ``"hager_zhang"``
        c1 (float, optional): sufficient-decrease constant, with
            ``0 < c1 < c2 < 1``; Hager-Zhang also needs ``c1 < 1/2``.
            Default: ``1e-4``
        c2 (float, optional): curvature constant. Default: ``0.9``
        hz_epsilon (float, optional): non-negative finite relative bound on the
            Hager-Zhang approximate-Wolfe loss increase; ignored by strong Wolfe.
            Default: ``1e-6``
        max_backtracks (int, optional): maximum trial evaluations after the first
            in each search. Default: ``20``
        max_step (float, optional): positive maximum change of a coordinate in
            one trial, in the units of ``x`` or scaled tangent coordinates;
            ``inf`` removes the cap. Default: ``1.0``
        ftol (float, optional): stop after an accepted step changes the loss by
            at most ``ftol * max(abs(f_old), abs(f_new))``. Default: ``0.0`` (off)
        gtol (float, optional): stop when the gradient max-norm is at most this
            absolute tolerance, checked at the starting point and every accepted
            point, in scaled tangent coordinates when applicable. Rescale this
            tolerance when rescaling the objective. ``0`` disables it; an exactly
            zero gradient still stops. Default: ``1e-5``
        xtol (float, optional): stop after an accepted step changes the stored
            point by at most ``xtol * (xtol + norm(x_old))`` in the 2-norm.
            Default: ``0.0`` (off)
        callback (Callable, optional): receives :class:`piazzi.IterationInfo`
            after every accepted or rejected iteration; returning ``True`` stops
            the run. Default: ``None``
        verbose (bool or int, optional): print progress before the callback,
            every iteration with ``True`` or every ``k``-th with an integer ``k``.
            Default: ``False``

    Returns:
        OptimizeResult: the last accepted point, with the shape, dtype and device
        of ``x0``, its loss and auxiliary output, iteration/evaluation counts and
        stopping verdict. Messages include ``gradient below gtol``,
        ``function change below ftol``, ``step below xtol``, ``line search failed``,
        ``no finite descent direction``, ``stopped by callback`` and ``max_iter reached``.

    See Also:
        - :func:`piazzi.minimize`: the high-level interface; use ``method="hzcg"``.
        - :func:`piazzi.lbfgs`: a limited-memory quasi-Newton alternative.

    Example::

        >>> res = piazzi.hzcg(lambda x: (x - 2).square().sum(), torch.zeros(3))
        >>> torch.allclose(res.x, torch.full((3,), 2.0)), res.converged
        (True, True)
    """
    if line_search not in ("hager_zhang", "strong_wolfe"):
        raise ValueError(f"line_search must be 'hager_zhang' or 'strong_wolfe', got {line_search!r}")
    if not 0 < c1 < c2 < 1:
        raise ValueError("line search needs 0 < c1 < c2 < 1")
    if line_search == "hager_zhang" and not (c1 < 0.5 and math.isfinite(hz_epsilon) and hz_epsilon >= 0):
        raise ValueError("hager_zhang needs c1 < 1/2 and a finite non-negative hz_epsilon")
    for name, value in (("max_iter", max_iter), ("max_backtracks", max_backtracks)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    for name, value in (("lr", lr), ("eta", eta)):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")
    if not max_step > 0:
        raise ValueError("max_step must be positive")
    check_tolerances(ftol, gtol, xtol)
    callback = with_progress(callback, verbose)
    x, shape = check_x0(x0)
    manifold = scaled_manifold(manifold, x_scale)
    n_fun_grad = 0
    # At most two search budgets: retain a failed conjugate search through its retry.
    cache: list[tuple[torch.Tensor, torch.Tensor, Any, torch.Tensor]] = []

    def evaluate(xv):
        nonlocal n_fun_grad
        for point, loss, output, grad in cache:
            if torch.equal(point, xv):
                return loss, output, grad
        with torch.enable_grad():
            base = xv.detach().clone()
            if manifold is None:
                var = base.reshape(shape).requires_grad_(True)
                point = var
            else:
                var = base.new_zeros(manifold.tangent_size(base)).requires_grad_(True)
                point = manifold.plus(base, var).reshape(shape)
            loss, output = split_aux(fun(point), has_aux)
            (grad,) = torch.autograd.grad(loss, var)
        n_fun_grad += 1
        loss, output, grad = loss.detach().clone(), _snapshot(detach_tree(output)), grad.detach().reshape(-1).clone()
        cache.append((xv.detach().clone(), loss, output, grad))
        return loss, output, grad

    def result(n_iter, converged, message):
        return OptimizeResult(
            x=x.reshape(shape).clone(),
            fun=f.clone(),
            aux=_snapshot(aux),
            n_iter=n_iter,
            n_fun_grad=n_fun_grad,
            converged=converged,
            message=message,
        )

    def notify(it, f_start, accepted):
        if callback is None:
            return False
        return bool(
            callback(
                IterationInfo(
                    it, x.reshape(shape).clone(), f.clone(), f_start.clone(), _snapshot(aux), accepted, n_fun_grad
                )
            )
        )

    def stationary():
        g_max = g.abs().max().item()
        if g_max == 0:
            return "gradient is zero"
        return "gradient below gtol" if gradient_small(gtol, g_max) else None

    def initial_length():
        return lr * min(1.0, 1.0 / max(g.abs().sum().item(), torch.finfo(g.dtype).tiny))

    f, aux, g = evaluate(x)
    if not torch.isfinite(f):
        return result(0, False, "objective is not finite at x0")
    if not bool(torch.isfinite(g).all()):
        return result(0, False, "gradient is not finite at x0")
    if g.numel() == 0:
        return result(0, True, "no free parameters")
    message = stationary()
    if message is not None:
        return result(0, True, message)
    d, conjugate, length = -g, False, initial_length()
    for it in range(max_iter):
        f_start, x_start = f, x
        slope = torch.dot(g, d).item()
        if not math.isfinite(slope) or slope >= 0:
            stop = notify(it, f_start, False)
            return result(it + 1, False, "stopped by callback" if stop else "no finite descent direction")
        cap = max_step / d.abs().max().item()
        length = min(length, cap)
        if length > 0:  # Scaling lr or max_step can underflow: neither search accepts a zero initial length.
            args = (x, f.item(), g, aux, d, length, cap, slope, False, manifold, c1, c2)
            if line_search == "hager_zhang":
                trial = hager_zhang_search(*args, hz_epsilon, max_backtracks, evaluate, retract)
            else:
                trial = wolfe_search(*args, max_backtracks, evaluate, retract)
            x_new, f_new, aux_new, g_new, length, _, _, ok = trial
            accepted = (
                ok and not torch.equal(x_new, x) and bool(torch.isfinite(f_new)) and bool(torch.isfinite(g_new).all())
            )
        else:
            x_new, f_new, aux_new, g_new = x, f, aux, g
            accepted = False
        if not accepted:
            stop = notify(it, f_start, False)
            if stop:
                return result(it + 1, False, "stopped by callback")
            if not conjugate:
                return result(it + 1, False, "line search failed")
            d, conjugate, length = -g, False, initial_length()
            continue
        old_g, old_d = g, d
        x, f, aux, g = x_new, f_new, aux_new, g_new
        cache[:] = [(x, f, aux, g)]
        stop = notify(it, f_start, True)
        message = stationary()
        if message is not None:
            return result(it + 1, True, message)
        if function_change_small(ftol, f_start.item(), f.item()):
            return result(it + 1, True, "function change below ftol")
        if relative_step_small(xtol, x_start, x):
            return result(it + 1, True, "step below xtol")
        if stop:
            return result(it + 1, False, "stopped by callback")
        d, conjugate = _direction(old_g, g, old_d, eta)
        length = STEP_GROWTH * length if conjugate else initial_length()
    return result(max_iter, False, "max_iter reached")
