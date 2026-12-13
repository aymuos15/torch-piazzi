"""Batched scalar minimisation: many independent problems, each with its own ``lbfgs``, ``bfgs`` or ``hzcg``.

Each problem runs its own copy of the solver, written as a generator of evaluation requests (:mod:`piazzi._requests`),
with its own line search, curvature history, stopping rules, counts and message. :func:`piazzi._batched.run_batched`
groups the pending requests of a round by kind and answers each group with one call of the user's batched function on
just those rows. The gradient of a call comes from one reverse-mode pass on the sum of its losses, which relies on the
rows being independent. A call of Armijo trials keeps its graph, and the rows that accept their trial get their
gradients from one backward through it before the next call (deferred gradients).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch

from ._batch import _slice_tree
from ._batched import (
    BatchedOptimizeResult,
    Deferred,
    _bounds_of_problems,
    _check_args,
    _not_called,
    _per_problem,
    _row_callback,
    _stack,
    _to_state,
    run_batched,
)
from ._hzcg import hzcg
from ._lbfgs import bfgs, lbfgs
from ._manifolds import Euclidean, Manifold, Scaled, XScale
from ._progress import start_batched_run, with_progress
from ._requests import FUN_GRAD, TRIAL, VALUE, requests_of
from ._results import Callback
from ._tensors import detach_tree, split_aux, transfer

__all__ = ["BATCHED_MINIMIZE_METHODS", "minimize_batched"]

#: The methods of :func:`piazzi.minimize_batched`.
BATCHED_MINIMIZE_METHODS = ("lbfgs", "bfgs", "hzcg")
_SOLVERS = {"lbfgs": lbfgs, "bfgs": bfgs, "hzcg": hzcg}


def _losses(out: Any, has_aux: bool, k: int) -> tuple[torch.Tensor, Any]:
    """The losses of a call, of shape ``(k,)``, and its auxiliary output."""
    loss, aux = split_aux(out, has_aux)
    if not isinstance(loss, torch.Tensor) or loss.shape != (k,):
        shape = tuple(loss.shape) if isinstance(loss, torch.Tensor) else type(loss).__name__
        raise ValueError(f"fun called on {k} points must return losses of shape ({k},), not {shape}")
    return loss, aux


class _ScalarAnswer:
    """The answers of a batched minimisation: values and gradients, trials with deferred gradients, and value_fun.

    ``fun`` and ``value_fun`` run on the device of ``x0``; the losses, gradients and auxiliary outputs of a call are
    split into one reply per row, the losses and gradients moved to ``state_device`` (where the problems' states are)
    in one transfer each. The gradient is taken with respect to the points, or on a manifold with respect to tangent
    steps from them (zero) through one batched ``plus``, and multiplied by each problem's ``x_scale``: the gradient in
    the scaled coordinates that each problem's solver works in.
    """

    def __init__(
        self,
        fun: Callable,
        value_fun: Callable | None,
        *,
        has_aux: bool,
        manifold: Manifold | None,
        shape: torch.Size,
        scale: torch.Tensor | None,
        per_problem_scale: bool,
        state_device: torch.device | str,
    ):
        self.fun = fun
        self.value_fun = value_fun
        self.has_aux = has_aux
        self.manifold = manifold
        self.shape = shape
        self.scale = scale
        self.per_problem_scale = per_problem_scale
        self.state_device = state_device

    def _split_args(self, chunk_args: tuple) -> tuple[tuple, torch.Tensor | None]:
        if self.per_problem_scale:
            return chunk_args[:-1], chunk_args[-1]
        return chunk_args, self.scale

    def _leaf(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        k = x.shape[0]
        if self.manifold is None:
            var = x.detach().clone().requires_grad_(True)
            return var, var
        flat = x.detach().reshape(k, -1)
        var = flat.new_zeros(k, self.manifold.tangent_size(flat[0])).requires_grad_(True)
        return var, self.manifold.plus(flat, var).reshape(k, *self.shape)

    def _gradients(self, grad: torch.Tensor, scale: torch.Tensor | None) -> list[torch.Tensor]:
        g = grad.detach().reshape(grad.shape[0], -1)
        if scale is not None:
            g = g * transfer(scale, g.device, g.dtype)  # a scalar, (n,) shared, or (k, n) for the call's problems
        return list(g.to(self.state_device, copy=True).unbind())

    def _host(self, loss: torch.Tensor) -> list[torch.Tensor]:
        # Copied: the losses stay in their dtype, on the side of the problems' states, and a function may reuse its
        # output buffer.
        return list(loss.detach().to(self.state_device, copy=True).unbind())

    def _aux_rows(self, aux: Any, k: int) -> list[Any]:
        if not self.has_aux:
            return [None] * k
        aux = detach_tree(aux)
        return [_slice_tree(aux, i, k) for i in range(k)]

    def __call__(self, kind: str, x: torch.Tensor, chunk_args: tuple) -> tuple[list[Any], Deferred | None]:
        k = x.shape[0]
        user_args, scale = self._split_args(chunk_args)
        if kind == VALUE:
            assert self.value_fun is not None  # a value request is only made with a value_fun
            with torch.no_grad():
                out = self.value_fun(x, *user_args)
            loss = out[0] if isinstance(out, tuple) else out
            if not isinstance(loss, torch.Tensor) or loss.shape != (k,):
                shape = tuple(loss.shape) if isinstance(loss, torch.Tensor) else type(loss).__name__
                raise ValueError(
                    f"a batched value_fun called on {k} points must return losses of shape ({k},), not {shape}"
                )
            return self._host(loss), None
        assert kind in (FUN_GRAD, TRIAL), kind
        with torch.enable_grad():
            var, point = self._leaf(x)
            loss, aux = _losses(self.fun(point, *user_args), self.has_aux, k)
            grad = torch.autograd.grad(loss.sum(), var)[0] if kind == FUN_GRAD else None
        losses, auxes = self._host(loss), self._aux_rows(aux, k)
        if grad is not None:
            return list(zip(losses, auxes, self._gradients(grad, scale), strict=True)), None
        call = object()  # marks the trials of this call: their gradients come from its graph, before the next call
        replies = [(losses[j], auxes[j], (call, j)) for j in range(k)]

        def deferred(positions: list[int]) -> list[torch.Tensor]:
            with torch.enable_grad():
                (grad,) = torch.autograd.grad(loss[positions].sum(), var)
            rows = grad[positions]
            row_scale = scale[positions] if self.per_problem_scale and scale is not None else scale
            return self._gradients(rows, row_scale)

        return replies, deferred


def minimize_batched(
    fun: Callable,
    x0: torch.Tensor,
    method: str = "lbfgs",
    *,
    args: Sequence = (),
    has_aux: bool = False,
    manifold: Manifold | None = None,
    x_scale: XScale | None = None,
    bounds: Any = None,
    callback: Callback | None = None,
    verbose: bool | int = False,
    max_batch: int | None = None,
    state_device: str | torch.device = "cpu",
    options: dict[str, Any] | None = None,
) -> BatchedOptimizeResult:
    """Minimise many independent scalar functions in batched calls, each with its own solver state.

    :func:`piazzi.minimize` for ``B`` independent problems at once: problem ``i`` minimises row ``i`` of
    ``fun(x, *args)`` from ``x0[i]`` with its own copy of the method (:func:`piazzi.lbfgs`, :func:`piazzi.bfgs` or
    :func:`piazzi.hzcg`): its own line search, curvature history or conjugate direction, stopping rules, evaluation
    counts and message, as if it were solved alone. A problem that has stopped is never evaluated again, and no
    problem's progress waits for another's: each round, the problems that need a value and gradient are evaluated by
    one call of ``fun`` on just their rows, those that need a value alone (a ``value_fun`` in ``options``) by one call
    of ``value_fun``.

    The gradients of a call come from one reverse-mode pass on the sum of its losses, which gives each row its own
    gradient because the rows are independent. With an Armijo search (``line_search="armijo"``, ``"gll"`` or
    ``"zh_average"`` of :func:`piazzi.lbfgs` and :func:`piazzi.bfgs`, without ``value_fun``), each trial is evaluated
    with its autograd graph kept, and the problems of the call that accept their trial get their gradients from one
    backward through the call's graph, which is then let go, before the next call. A backward for some of the rows of
    a call costs about as much as one for all of them: when most rows reject their trials, the deferred gradients save
    less than in single runs. Each accepted trial still counts one ``n_fun_grad`` and each rejected one ``n_fun``, as
    alone.

    Each problem's solver state (its point, loss, gradient, curvature history, bounds and scales) is kept on
    ``state_device``, the CPU by default, in the dtype of ``x0``; the points of a call move to the device of ``x0`` in
    one transfer, and its losses and gradients come back in one transfer each. Each problem's solver reads its own
    small tensors one at a time to decide (accept a trial, update its history, stop): on the CPU these reads never wait
    on an accelerator, which is faster than keeping the state on the device of ``x0`` in the cases measured (see the
    user guide). A problem may differ
    from its single-problem run in the last bits (a batched kernel can round differently from one point at a time),
    and its path can then diverge near a tolerance: compare batched and single runs to a tolerance, and rate-based
    sweeps by their failure rates.

    Args:
        fun (Callable): ``fun(x, *args) -> loss``, or ``(loss, aux)`` with ``has_aux=True``, for a batch ``x`` of
            shape ``(k, *shape)``: ``loss`` of shape ``(k,)``, differentiable with respect to ``x``, and every tensor
            of ``aux`` with a leading dimension of size ``k``. ``k`` changes from call to call. Rows must be
            independent: ``loss[j]`` depends only on row ``j`` of ``x`` and of ``args``, and nothing may be cached by
            position between calls. A function of one problem becomes one of a batch with :func:`torch.func.vmap`.
        x0 (Tensor): the starting points, of shape ``(B, *shape)``: one problem per row.
        method (str, optional): ``"lbfgs"``, ``"bfgs"`` or ``"hzcg"``. Default: ``"lbfgs"``

    Keyword Args:
        args (tuple, optional): per-problem data, tensors (or nested containers of tensors) with a leading dimension
            of size ``B``, passed to ``fun`` (and ``value_fun``) with the rows of the problems in the call, in the
            same order as ``x``. Data shared by all problems belongs in a closure. A caller that needs each row's
            problem number passes ``torch.arange(B)`` here. Default: ``()``
        has_aux (bool, optional): whether ``fun`` also returns an auxiliary output. Default: ``False``
        manifold (Manifold, optional): keeps each problem's ``x`` on a manifold; the gradients of a call are taken
            through one batched ``plus`` (see :class:`piazzi.Manifold`). Default: ``None``
        x_scale (float or Tensor, optional): the characteristic size of each variable (each tangent coordinate on a
            manifold), as in :func:`piazzi.lbfgs`: a float, a tensor (or sequence) of shape ``(n,)`` shared by all
            problems, or a tensor (or nested sequence) of shape ``(B, n)``, one row per problem. Default: ``None``
        bounds (tuple or Tensor, optional): the box of :func:`piazzi.lbfgs` (L-BFGS-B), shared or per problem, in the
            forms of :func:`piazzi.least_squares_system_batched`: ``(lb, ub)``, each a float, a tensor of shape
            ``shape`` or of shape ``(B, *shape)``; a tensor of ``(min, max)`` rows, ``(n, 2)`` or ``(B, n, 2)``; or an
            object with ``lb`` and ``ub``. Default: ``None``
        callback (Callable, optional): ``callback(info)``, called after every iteration of each problem with its own
            :class:`piazzi.IterationInfo` (its iteration and counts), whose ``problem`` is the problem's row of ``x0``;
            returning ``True`` stops that problem alone (``"stopped by callback"``). Default: ``None``
        verbose (bool or int, optional): print each problem's iterations (every ``k``-th with an integer ``k``) with
            :func:`piazzi.print_progress`, one header for the batch and the problem's row of ``x0`` in a first
            column, before ``callback``. Default: ``False``
        max_batch (int, optional): the most points in one call of ``fun`` or ``value_fun``: a larger group is split
            into several calls. ``None`` puts every pending problem of a kind in one call. Default: ``None``
        state_device (str or torch.device, optional): where each problem's solver state is kept, apart from the device
            of ``x0`` where ``fun`` runs. It must support the dtype of ``x0`` (MPS has no float64).
            Default: ``"cpu"``
        options (dict, optional): the keyword arguments of the method's solver (``max_iter``, ``line_search``,
            ``history_size``, ``gtol``, ...), applied to every problem. ``value_fun``, if given, is batched like
            ``fun``: ``value_fun(x, *args) -> loss`` of shape ``(k,)``. Default: ``None``

    Returns:
        BatchedOptimizeResult: the result of each problem, stacked.

    See Also:
        - :func:`piazzi.minimize`: one problem.
        - :func:`piazzi.lbfgs`, :func:`piazzi.bfgs` and :func:`piazzi.hzcg`: the solvers each problem runs, which
          document the options.
        - :func:`piazzi.least_squares_batched`: the same for least-squares problems.

    Example::

        >>> targets = torch.tensor([[1.0, 2.0], [-1.0, 0.5], [3.0, -2.0]], dtype=torch.float64)
        >>> def fun(x, target):
        ...     return ((x - target) ** 2).sum(-1) + 0.1 * (x**4).sum(-1)
        >>> res = piazzi.minimize_batched(fun, torch.zeros(3, 2, dtype=torch.float64), args=(targets,))
        >>> res.converged
        tensor([True, True, True])
        >>> res.n_fun_grad.tolist() == [res.row(i).n_fun_grad for i in range(3)]
        True
    """
    if method not in BATCHED_MINIMIZE_METHODS:
        raise ValueError(f"method must be one of {BATCHED_MINIMIZE_METHODS} in a batched run, not {method!r}")
    if not isinstance(x0, torch.Tensor) or not x0.is_floating_point() or x0.dim() < 1:
        raise TypeError("x0 must be a floating-point tensor of shape (B, *shape), one starting point per row")
    if x0.shape[0] == 0:
        raise ValueError("x0 must hold at least one problem (B >= 1)")
    if max_batch is not None and not (isinstance(max_batch, int) and max_batch >= 1):
        raise ValueError("max_batch must be a positive integer or None")
    options = dict(options or {})
    for name in ("fun", "x0", "args", "has_aux", "manifold", "x_scale", "bounds", "callback", "verbose"):
        if name in options:
            raise TypeError(f"pass {name} as an argument of minimize_batched, not in options")
    value_fun = options.pop("value_fun", None)
    if value_fun is not None and method == "hzcg":
        raise ValueError("hzcg does not take a value_fun")
    if bounds is not None and method != "lbfgs":
        raise ValueError(f"bounds need method='lbfgs' (L-BFGS-B), not {method!r}")
    # One printer for the whole batch, so that its header comes once; each problem's rows carry info.problem.
    callback = with_progress(callback, verbose)
    start_batched_run(callback)  # a printer reused from an earlier run prints this run's header
    batch, shape, device = x0.shape[0], x0.shape[1:], x0.device
    state_device = torch.device(state_device)
    if state_device.type == "mps" and x0.dtype == torch.float64:
        raise ValueError("state_device is MPS, which has no float64: pass x0 in float32, or keep the state elsewhere")
    args = _check_args(args, batch)
    problem_bounds = _bounds_of_problems(bounds, batch, shape, state_device)
    # Per-problem scales go to each problem's solver, which builds its own scaled manifold as a single run does, and
    # travel with args (as their last entry) so that a call's gradients are rescaled with its problems' scales.
    scales: list[Any] = [x_scale] * batch
    scale: torch.Tensor | None = None
    per_problem_scale = False
    if x_scale is not None:
        if isinstance(x_scale, (list, tuple)):  # a sequence of numbers, or of rows of numbers (one per problem)
            x_scale = torch.as_tensor(x_scale, dtype=torch.float64)  # float64, as Scaled keeps a float's precision
        if isinstance(x_scale, torch.Tensor):
            # On the state device, once, as in least_squares_system_batched: a scale left elsewhere would be copied
            # for every problem and every step, waiting on the device each time. MPS has no float64: float32 there.
            x_scale = _to_state(x_scale, state_device)
        base = Euclidean() if manifold is None else manifold
        rows_of_scale = _per_problem(x_scale, batch, 1, "x_scale")  # a scale is a vector of tangent coordinates
        if rows_of_scale is not None:
            scales = list(rows_of_scale)
            scale = torch.stack([Scaled(base, row).scale for row in rows_of_scale])  # validates each row
            per_problem_scale = True
            args = (*args, scale)
        else:
            scales = [x_scale] * batch
            scale = Scaled(base, x_scale).scale  # validates the scale once
    host = x0.detach().to(state_device)
    solver = requests_of(_SOLVERS[method])
    extra: dict[str, Any] = {}
    if value_fun is not None:
        extra["value_fun"] = _not_called
    rows = []
    for i in range(batch):
        if bounds is not None:
            extra["bounds"] = problem_bounds[i]
        rows.append(
            solver(
                _not_called,
                host[i],
                has_aux=has_aux,
                manifold=manifold,
                x_scale=scales[i],
                callback=_row_callback(callback, i, device),
                **extra,
                **options,
            )
        )
    answer = _ScalarAnswer(
        fun,
        value_fun,
        has_aux=has_aux,
        manifold=manifold,
        shape=shape,
        scale=scale,
        per_problem_scale=per_problem_scale,
        state_device=state_device,
    )
    results = run_batched(rows, answer, args=args, shape=shape, device=device, max_batch=max_batch)
    return _stack(results, device, state_device, shape, x0.dtype)
