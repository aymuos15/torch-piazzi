"""PyTorch front end for ``scipy.optimize.minimize``."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import replace
from typing import Any, cast

import numpy as np
import scipy.optimize
import torch

from .._common import OptimizeResult, check_x0, detach_tree, split_aux
from .._progress import with_progress
from ._convert import bounds_to_scipy, iteration_callback, n2t, t2n
from ._least_squares import _bind

__all__ = ["minimize"]

# What hess and hessp default to when the user gives neither: Hessian-vector products for the methods that
# need only those, the full Hessian for those that need the matrix, and SciPy's own default otherwise.
AUTO_HESSP = {"newton-cg", "trust-ncg", "trust-krylov"}
AUTO_HESS = {"trust-exact", "dogleg"}

# Methods that use no derivatives: SciPy warns if given a gradient, and computing one is waste.
GRADIENT_FREE = {"nelder-mead", "powell", "cobyla", "cobyqa"}
# Keep recent callback outputs and pin the best one without retaining every trial's tensors.
RECENT_AUX_LIMIT = 8


def minimize(
    fun: Callable,
    x0: torch.Tensor,
    method: str | Callable | None = None,
    *,
    jac: str | Callable | None = "autodiff",
    hess: str | Callable | Any = "auto",
    hessp: str | Callable | None = "auto",
    bounds=None,
    has_aux: bool = False,
    callback: Callable | None = None,
    verbose: bool | int = False,
    options: dict[str, Any] | None = None,
    **kwargs,
) -> OptimizeResult:
    """Run :func:`scipy.optimize.minimize` on a scalar function written in PyTorch.

    It has the calling convention of :func:`piazzi.minimize` (``fun``, ``x0``, ``method``,
    ``has_aux``, ``callback`` and ``options``), so you can swap backends to compare them;
    ``method`` and the keys of ``options`` are SciPy's. ``fun`` runs in the dtype and on the
    device of ``x0``; SciPy itself works in float64 on the CPU, and the wrapper converts at
    each call. Use a float64 ``x0`` for tight tolerances: SciPy's line searches and finite
    differences struggle with float32 noise.

    The result is SciPy's: ``x`` is the point the method ends at, which is its best point for the
    monotone methods (line-search and trust-region ones; Nelder-Mead returns its best vertex) but not
    guaranteed otherwise. To be sure of the best point evaluated, track it in ``callback``.

    Nelder-Mead, Powell, COBYLA and COBYQA evaluate the objective under ``torch.no_grad()``.
    These methods expect a deterministic objective. The wrapper reuses saved values and keeps
    auxiliary outputs only for recent points and the best evaluated point. If the returned
    point has no saved value or needs an auxiliary output that was evicted, the wrapper calls
    the objective there and counts that call in ``n_fun``.

    Second-order information defaults to autograd, as the gradient does. With ``hess`` and
    ``hessp`` both left at ``"auto"``, ``"Newton-CG"``, ``"trust-ncg"`` and ``"trust-krylov"``
    use ``hessp="autodiff"``, ``"trust-exact"`` and ``"dogleg"`` (which need the matrix) use
    ``hess="autodiff"``, and every other method gets ``None``, as in SciPy. If either is given
    (``None`` included), the other ``"auto"`` becomes ``None``, so ``hess=None`` restores
    SciPy's behaviour.

    Autodiff second derivatives differentiate the gradient a second time, so they need an
    objective whose backward pass is itself differentiable. A custom
    :class:`torch.autograd.Function` without a double backward makes the default raise a
    ``RuntimeError``, and a piecewise-linear objective (``relu``, ``abs``) has a Hessian that is
    zero almost everywhere, which stalls the Newton-type methods. For Newton-CG, pass
    ``hess=None`` to approximate Hessian-vector products by finite differences of the gradient
    instead (or ``hess="2-point"`` for the trust-region methods that take a full Hessian).
    Autodiff Hessian-vector products reuse the graph of the gradient evaluation at the same
    ``x`` when ``jac="autodiff"``, keeping it in memory until the next evaluation.

    Args:
        fun (Callable): ``fun(x) -> loss``, or ``(loss, aux)`` with ``has_aux=True``, where
            ``x`` has the shape of ``x0`` and ``loss`` is a scalar tensor.
        x0 (Tensor): starting point, of any shape.
        method (str or Callable, optional): any SciPy method (``"BFGS"``, ``"L-BFGS-B"``,
            ``"Newton-CG"``, ``"trust-exact"``, ...). Default: ``None``, which lets SciPy
            choose.

    Keyword Args:
        jac (str or Callable, optional): ``"autodiff"`` computes the value and gradient
            together with autograd, in one evaluation; a callable ``jac(x) -> grad`` in
            PyTorch; or SciPy's finite differences (``"2-point"``, ``"3-point"``, or
            ``None``; not ``"cs"``). Methods that use no gradient (Nelder-Mead, Powell,
            COBYLA, COBYQA) get none. Default: ``"autodiff"``
        hess (str or Callable, optional): ``"auto"`` to choose by method (see above);
            ``"autodiff"`` for the exact Hessian from autograd; a callable ``hess(x) -> H`` in
            PyTorch returning a tensor of shape ``(n, n)``; or anything SciPy accepts
            (``"2-point"``, or a :class:`scipy.optimize.HessianUpdateStrategy` such as
            :class:`scipy.optimize.BFGS`). ``None`` is SciPy's own behaviour: Newton-CG
            approximates Hessian-vector products by finite differences of the gradient, and the
            trust-region methods raise an error. Only Newton-type and trust-region methods use
            it. Default: ``"auto"``
        hessp (str or Callable, optional): ``"auto"`` as for ``hess``; ``"autodiff"`` for
            Hessian-vector products from autograd (double backward, without forming ``H``); or a
            callable ``hessp(x, p) -> H @ p`` in PyTorch. Default: ``"auto"``
        bounds (scipy.optimize.Bounds or Tensor, optional): as in SciPy; a
            :class:`scipy.optimize.Bounds` holding tensors, or a tensor of shape ``(n, 2)``
            of ``(min, max)`` pairs, is converted. Default: ``None``
        has_aux (bool, optional): whether ``fun`` also returns an auxiliary output (any tree
            of tensors), returned detached in ``result.aux``. Default: ``False``
        callback (Callable, optional): called after every iteration with an
            :class:`piazzi.IterationInfo` (tensors, with the evaluation counts so far), as
            for the native solvers; returning ``True`` stops the run. ``aux`` is set when
            SciPy's last evaluation was at the iterate. TNC reports only ``x`` (``fun`` is
            then NaN unless known) and cannot be stopped. Default: ``None``
        verbose (bool or int, optional): print a table of the run's progress with
            :func:`piazzi.print_progress` before calling ``callback``: ``True`` prints every
            iteration and an integer ``k`` every ``k``-th one. Default: ``False``
        options (dict, optional): SciPy's method-specific options. Default: ``None``
        args (tuple, optional): as in SciPy, extra arguments for ``fun`` and callable
            ``jac``, ``hess`` and ``hessp``. Default: ``()``
        **kwargs: other keyword arguments of :func:`scipy.optimize.minimize` (``tol``,
            ``constraints``, ...). Constraint functions receive NumPy arrays.

    Returns:
        OptimizeResult: ``x`` with the shape, dtype and device of ``x0``, ``fun`` the final
        value and ``aux`` its auxiliary output (with ``has_aux``). ``n_iter`` is SciPy's
        ``nit``. The counts are calls the wrapper made, not SciPy's ``nfev`` / ``njev`` /
        ``nhev``: ``n_fun_grad`` counts value-and-gradient evaluations (``jac="autodiff"``)
        or calls to a callable ``jac``, ``n_fun`` value-only ones (including
        finite-difference ones), and ``n_system`` Hessian or Hessian-vector product
        evaluations. ``converged`` is SciPy's ``success``, and ``raw`` is SciPy's own
        result. ``fun`` and ``aux`` correspond to SciPy's final ``x``. For derivative-free
        methods saved values and retained auxiliary outputs are reused when available. For other
        methods, if SciPy did not evaluate there last, the wrapper evaluates ``fun`` once more,
        which the counts do not include.

    See Also:
        - :func:`piazzi.minimize`: the native interface with the same calling convention.

    Example::

        >>> def rosenbrock(x):
        ...     return (100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2).sum()
        >>> res = piazzi.scipy.minimize(rosenbrock, torch.tensor([-1.2, 1.0], dtype=torch.float64), method="BFGS")
        >>> res.x
        tensor([1.0000, 1.0000], dtype=torch.float64)
    """
    callback = with_progress(callback, verbose)
    like, shape = check_x0(x0)
    if jac == "cs" or hess == "cs":
        raise ValueError("complex-step derivatives ('cs') are not supported: use 'autodiff' or finite differences")
    # SciPy's extra arguments are bound to the PyTorch functions, which the adapters call without them.
    args = kwargs.pop("args", ())
    args = args if isinstance(args, tuple) else (args,)
    if args:
        fun = _bind(fun, args, {})
        jac = _bind(jac, args, {}) if callable(jac) else jac
        if callable(hess) and not isinstance(hess, scipy.optimize.HessianUpdateStrategy):
            hess = _bind(hess, args, {})
        hessp = _bind(hessp, args, {}) if callable(hessp) else hessp
    if hess == "auto" and hessp == "auto":
        name = method.lower() if isinstance(method, str) else ""
        hess, hessp = ("autodiff" if name in AUTO_HESS else None), ("autodiff" if name in AUTO_HESSP else None)
    else:
        hess = None if isinstance(hess, str) and hess == "auto" else hess
        hessp = None if isinstance(hessp, str) and hessp == "auto" else hessp
    if isinstance(method, str) and method.lower() in AUTO_HESS and hess is None and hessp is not None:
        raise ValueError(f"method {method!r} needs the Hessian matrix: pass hess (e.g. hess='autodiff'), not hessp")
    n = like.numel()
    last: dict[str, Any] = {}
    counts = {"fg": 0, "f": 0, "sys": 0}
    graph: dict[str, Any] = {}  # the last gradient with its graph, when Hessian-vector products will need it
    gradient_free = isinstance(method, str) and method.lower() in GRADIENT_FREE

    def to_torch(xn):
        return n2t(xn, like).reshape(shape)

    def record(xn, loss, aux):
        last.update(x=np.array(xn), fun=loss.detach(), aux=detach_tree(aux))
        last.setdefault("start", last["fun"])

    def value(xn, count=True):
        with torch.no_grad():
            loss, aux = split_aux(fun(to_torch(xn)), has_aux)
        record(xn, loss, aux)
        counts["f"] += count
        return loss.item()

    def memoised_evaluation():
        cpu_like = torch.empty(0, dtype=like.dtype, device="cpu")
        saved_values: dict[bytes, tuple[float, torch.dtype]] = {}
        recent_aux: OrderedDict[bytes, Any] = OrderedDict()
        best_key, best_loss, best_aux = None, float("inf"), None

        def evaluate(xn, *, final=False):
            nonlocal best_key, best_loss, best_aux
            # Key the point in the dtype the objective sees, before transferring it to the device.
            point = None if like.dtype == torch.float64 else n2t(xn, cpu_like)
            key = (
                (np.asarray(xn, dtype=np.float64) + 0.0).tobytes()
                if point is None
                else (point + 0.0).view(torch.uint8).numpy().tobytes()
            )
            if key not in saved_values or (final and has_aux and key != best_key and key not in recent_aux):
                x = to_torch(xn) if point is None else point.to(like.device).reshape(shape)
                with torch.no_grad():
                    loss, aux = split_aux(fun(x), has_aux)
                scalar_value = loss.item()
                saved_values[key] = scalar_value, loss.dtype
                counts["f"] += 1
                snapshot = None
                if has_aux:
                    snapshot = detach_tree(aux, clone=True)
                    if scalar_value < best_loss:
                        best_key, best_loss, best_aux = key, scalar_value, snapshot
                    recent_aux[key] = snapshot
                    recent_aux.move_to_end(key)
                    if len(recent_aux) > RECENT_AUX_LIMIT:
                        recent_aux.popitem(last=False)
                return scalar_value, loss.dtype, snapshot
            scalar_value, dtype = saved_values[key]
            return scalar_value, dtype, best_aux if key == best_key else recent_aux.get(key)

        return evaluate

    evaluate_value = memoised_evaluation() if gradient_free else None

    def derivative_free_value(xn):
        assert evaluate_value is not None
        scalar_value, dtype, aux = evaluate_value(xn)
        if callback is not None:
            record(xn, like.new_tensor(scalar_value, dtype=dtype), aux)
        return scalar_value

    def derivative_free_callback(info):
        assert callback is not None
        # Clone only when the snapshot is about to reach user code, not on every trial.
        return callback(
            replace(
                info,
                fun=info.fun.clone(),
                fun_start=info.fun_start.clone(),
                best_fun=None,
                aux=detach_tree(info.aux, clone=True),
            )
        )

    def value_and_grad(xn):
        xg = to_torch(xn).requires_grad_(True)
        with torch.enable_grad():
            loss, aux = split_aux(fun(xg), has_aux)
            (g,) = torch.autograd.grad(loss, xg, create_graph=hessp == "autodiff")
        if hessp == "autodiff":
            graph.update(x=np.array(xn), xg=xg, g=g)  # for autodiff_hessp, which then needs no new evaluation
        record(xn, loss, aux)
        counts["fg"] += 1
        return loss.item(), t2n(g).reshape(-1)

    def scalar(x):
        return split_aux(fun(x), has_aux)[0]

    # What SciPy gets for fun, jac, hess and hessp: callables, or values it understands.
    scipy_fun: Callable = derivative_free_value if gradient_free else value
    scipy_jac: Any = jac
    scipy_hess: Any = hess
    scipy_hessp: Any = hessp
    if gradient_free and jac == "autodiff":
        scipy_jac = None
    elif jac == "autodiff":
        scipy_fun, scipy_jac = value_and_grad, True
    elif callable(jac):
        user_jac: Callable[[torch.Tensor], torch.Tensor] = jac

        def callable_jac(xn):
            counts["fg"] += 1
            with torch.no_grad():
                return t2n(user_jac(to_torch(xn))).reshape(-1)

        scipy_jac = callable_jac

    if hess == "autodiff":

        def autodiff_hess(xn):
            counts["sys"] += 1
            hess_t = torch.autograd.functional.hessian(scalar, to_torch(xn))
            assert isinstance(hess_t, torch.Tensor)  # a tuple only for a tuple of inputs; the input is one tensor
            return t2n(hess_t).reshape(n, n)

        scipy_hess = autodiff_hess
    elif callable(hess) and not isinstance(hess, scipy.optimize.HessianUpdateStrategy):
        # callable() narrows hess to object; here it is a user's hess(x) -> H, not a HessianUpdateStrategy.
        user_hess = cast(Callable[[torch.Tensor], torch.Tensor], hess)

        def callable_hess(xn):
            counts["sys"] += 1
            with torch.no_grad():
                return t2n(user_hess(to_torch(xn))).reshape(n, n)

        scipy_hess = callable_hess

    if hessp == "autodiff":

        def autodiff_hessp(xn, pn):
            counts["sys"] += 1
            if "x" in graph and np.array_equal(graph["x"], xn):
                xg, g = graph["xg"], graph["g"]  # the gradient evaluation at this point left its graph
            else:
                xg = to_torch(xn).requires_grad_(True)
                with torch.enable_grad():
                    (g,) = torch.autograd.grad(scalar(xg), xg, create_graph=True)
            with torch.enable_grad():
                # An affine objective has a constant gradient with no graph: its Hessian is zero.
                hv = None
                if g.requires_grad:
                    (hv,) = torch.autograd.grad(g, xg, grad_outputs=to_torch(pn), allow_unused=True, retain_graph=True)
            if hv is None:
                hv = torch.zeros_like(xg)
            return t2n(hv).reshape(-1)

        scipy_hessp = autodiff_hessp
    elif callable(hessp):
        user_hessp: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = hessp

        def callable_hessp(xn, pn):
            counts["sys"] += 1
            with torch.no_grad():
                return t2n(user_hessp(to_torch(xn), to_torch(pn))).reshape(-1)

        scipy_hessp = callable_hessp

    res = scipy.optimize.minimize(
        scipy_fun,
        t2n(like),
        method=method,
        jac=scipy_jac,
        hess=scipy_hess,
        hessp=scipy_hessp,
        bounds=bounds_to_scipy(bounds),
        callback=iteration_callback(
            derivative_free_callback if callback is not None and gradient_free else callback,
            like,
            shape,
            last,
            counts,
            lambda r: r.fun,
        ),
        options=options,
        **kwargs,
    )
    # SciPy's final x is usually the last point evaluated; otherwise evaluate it once more.
    if evaluate_value is not None:
        scalar_value, dtype, aux = evaluate_value(res.x, final=True)
        record(res.x, like.new_tensor(scalar_value, dtype=dtype), aux)
    elif "x" not in last or not np.array_equal(last["x"], res.x):
        value(res.x, count=False)
    return OptimizeResult(
        x=to_torch(res.x),
        fun=last["fun"],
        aux=last["aux"],
        n_iter=getattr(res, "nit", 0) or 0,
        n_fun_grad=counts["fg"],
        n_fun=counts["f"],
        n_system=counts["sys"],
        converged=bool(res.success),
        message=str(res.message),
        raw=res,
    )
