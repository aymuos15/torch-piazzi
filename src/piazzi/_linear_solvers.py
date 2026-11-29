"""Linear solvers for the damped normal equations ``(H + diag(damping)) d = -g`` of :func:`gauss_newton`.

``H`` is a dense tensor or a sparse COO/CSR tensor and ``damping`` a vector (n,) added to
its diagonal (``lam`` everywhere for identity damping, ``lam * diag(H)`` for Marquardt
damping). A solver is any callable ``solver(model, damping) -> d`` on a
:class:`~piazzi.LocalQuadraticModel`, which the solvers call to pick
:func:`dense_solver` for a dense ``H`` and :func:`cg_solver` for a sparse one, unless
``linear_solver`` says otherwise. A solver may set a ``requires`` attribute, a set of the
:attr:`~piazzi.LocalQuadraticModel.capabilities` it needs, which the model checks before the solver runs.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import torch

from ._sparse import diagonal, is_sparse, matvec

if TYPE_CHECKING:
    from ._local_quadratic_model import LocalQuadraticModel

__all__ = ["LinearSolver", "cg_solver", "dense_solver", "lsmr_solver", "qr_solver"]

#: Signature of a linear solver for :func:`piazzi.gauss_newton`: ``solver(model, damping) -> d``
#: solves ``(H + diag(damping)) d = -g`` for the :class:`~piazzi.LocalQuadraticModel` ``model``
#: (``model.H`` of shape ``(n, n)``, dense or sparse COO or CSR, and ``model.g`` of shape
#: ``(n,)``), with ``damping`` and ``d`` of shape ``(n,)``.
LinearSolver = Callable[["LocalQuadraticModel", torch.Tensor], torch.Tensor]


def dense_solver(model: LocalQuadraticModel, damping: torch.Tensor) -> torch.Tensor:
    """Solve the damped normal equations directly, with :func:`torch.linalg.solve`.

    The default :data:`piazzi.LinearSolver` of :func:`piazzi.gauss_newton` for a dense ``H``.
    A sparse ``H`` is densified first.

    Args:
        model (LocalQuadraticModel): the model, with a curvature ``H`` of shape ``(n, n)``, dense or
            sparse, and a gradient ``g`` of shape ``(n,)``.
        damping (Tensor): diagonal damping of shape ``(n,)``.

    Returns:
        Tensor: the step ``d`` of shape ``(n,)`` that solves ``(H + diag(damping)) d = -g``.
    """
    H = model.H.to_dense() if is_sparse(model.H) else model.H
    return torch.linalg.solve(H + torch.diag(damping), -model.g)


def qr_solver() -> LinearSolver:
    """Make a solver that works on the Jacobian by QR, without forming ``J^T J``.

    Forming the normal equations squares the condition number of the problem; solving the damped
    least-squares problem ``min ||J d + r||^2 + sum(damping * d^2)`` by QR does not, as in MINPACK's
    ``lmder`` (``method="lm"`` of :func:`scipy.optimize.least_squares`). It needs a model that has the
    Jacobian, made by :meth:`piazzi.LocalQuadraticModel.from_jacobian` (what :func:`piazzi.least_squares`
    gives); a model with only ``H`` makes the solve raise a :class:`ValueError`.

    The QR factorisation of ``J`` is done once per model, as the triangular factor ``R`` of ``[J, -r]``
    (a temporary copy of ``J`` with the extra column is factorised, and ``Q`` is never stored), and kept with the
    model. Each damping value then
    costs the QR of the small ``(k + n, n)`` matrix ``[R; diag(sqrt(damping))]``, with ``k = min(m, n)``, so a
    rejected trial that raises the damping needs no new pass over ``J``.

    Returns:
        LinearSolver: ``solver(model, damping) -> d``, for the ``linear_solver`` argument of
        :func:`piazzi.gauss_newton`, also selected by ``linear_solver="qr"``.
    """
    return _QRSolver()


class _QRSolver:
    """The solver of :func:`qr_solver`: a callable that says in ``requires`` what it needs from the model."""

    requires = frozenset({"J", "J_dense"})

    def __call__(self, model: LocalQuadraticModel, damping: torch.Tensor) -> torch.Tensor:
        J, r = model.J, model.r
        assert J is not None and r is not None  # the model has the "J" capability: `requires` says so
        factor = model._cache.get("qr")
        if factor is None:
            m, n = J.shape
            k = min(m, n)
            # The triangular factor of [J, -r]: R in the first n columns, c = Q^T (-r) in the last one.
            R_aug = torch.linalg.qr(torch.cat([J, -r[:, None]], dim=1), mode="r").R
            factor = model._cache["qr"] = (R_aug[:k, :n], R_aug[:k, n])
        R, c = factor
        n = R.shape[1]
        A = torch.cat([R, torch.diag(damping.sqrt())])
        b = torch.cat([c, c.new_zeros(n)])
        Q, R2 = torch.linalg.qr(A)
        return torch.linalg.solve_triangular(R2, (Q.T @ b)[:, None], upper=True)[:, 0]


def cg_solver(
    tol: float = 1e-6,
    max_iter: int = 500,
    preconditioner: str | Callable[[torch.Tensor, torch.Tensor], Callable] | None = "jacobi",
) -> LinearSolver:
    """Make a preconditioned conjugate-gradient solver for large sparse normal equations.

    The returned :data:`piazzi.LinearSolver` is the default of :func:`piazzi.gauss_newton`
    for a sparse ``H``. It uses CG from `torchsparsegradutils`_, which needs the optional
    dependency (``pip install "piazzi[sparse]"``). ``H`` is only used through its diagonal
    and matrix-vector products, so it can be any sparse layout that ``H @ v`` supports. CG
    stops at a relative residual of ``tol`` or after ``max_iter`` iterations, without a
    warning: an inexact step is fine for Gauss-Newton and Levenberg-Marquardt, whose line
    search or gain ratio checks it. If CG breaks down (a numerically singular damped
    system), the solver returns the preconditioned gradient step ``-M^{-1} g`` instead,
    which is still a descent direction.

    Args:
        tol (float, optional): relative residual at which CG stops; must be positive.
            Default: ``1e-6``
        max_iter (int, optional): maximum number of CG iterations per solve.
            Default: ``500``
        preconditioner (str or Callable, optional): ``"jacobi"`` divides by
            ``diag(H) + damping``. A callable ``preconditioner(H, damping)`` returning
            ``v -> M^{-1} v`` supplies your own (for example block-Jacobi, inverting each
            parameter block's diagonal block). ``None`` disables preconditioning.
            Default: ``"jacobi"``

    Returns:
        LinearSolver: ``solver(model, damping) -> d``, for the ``linear_solver`` argument of
        :func:`piazzi.gauss_newton`.

    .. _torchsparsegradutils: https://github.com/cai4cai/torchsparsegradutils
    """
    if not tol > 0:
        raise ValueError(f"tol must be positive, got {tol!r}")
    if not (preconditioner is None or preconditioner == "jacobi" or callable(preconditioner)):
        raise ValueError(f"preconditioner must be 'jacobi', a callable or None, got {preconditioner!r}")
    try:
        from torchsparsegradutils.utils import linear_cg
    except ImportError as err:
        raise ImportError(
            'cg_solver needs torchsparsegradutils: pip install "piazzi[sparse]", '
            "or pass another linear_solver (for example piazzi.dense_solver)"
        ) from err

    def solve(model, damping):
        H, g = model.H, model.g
        precond: Callable | None
        if preconditioner == "jacobi":
            inv_diag = 1.0 / (diagonal(H) + damping).clamp(min=torch.finfo(H.dtype).tiny)

            def jacobi(v):
                return v * (inv_diag if v.dim() == 1 else inv_diag[:, None])

            precond = jacobi
        elif preconditioner is None:
            precond = None
        else:
            precond = preconditioner(H, damping)

        def matmul(v):
            return (H @ v if v.dim() == 2 else matvec(H, v)) + (damping * v if v.dim() == 1 else damping[:, None] * v)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "CG terminated", UserWarning)
            try:
                # Without the optional outputs, linear_cg returns the solution alone.
                return cast(
                    torch.Tensor,
                    linear_cg(
                        matmul,
                        -g,
                        tolerance=tol,
                        max_iter=max_iter,
                        max_tridiag_iter=min(max_iter, 20),
                        preconditioner=precond,
                    ),
                )
            except RuntimeError as err:
                if "breakdown" not in str(err):
                    raise
                d = -(precond(g) if precond is not None else g)
                return d if torch.isfinite(d).all() else -g

    return solve


def lsmr_solver(atol: float = 1e-10, btol: float = 1e-10, conlim: float = 0.0, max_iter: int = 500) -> LinearSolver:
    """Make a solver that runs LSMR on the Jacobian, which is only used through products.

    LSMR (Fong and Saunders) minimises ``||J d + r||^2 + sum(damping * d^2)`` iteratively, from products with ``J``
    and ``J^T`` alone: ``J^T J`` is never formed, so the condition number is not squared, as with
    :func:`piazzi.qr_solver`. Nothing is factorised and ``J`` is not copied (QR makes one temporary copy and costs
    ``O(m n^2)``), so it suits a large ``J``, sparse (COO, CSR or CSC) or dense. Which of the two is faster on a dense
    ``J`` depends on ``n`` and on the conditioning of the damped problem, since LSMR needs more iterations the worse
    it is: for ``m = 30000`` and ``n = 1500``, one step takes 0.4 s with LSMR and 2.5 s with QR when ``J`` is well
    conditioned, but QR is 7 to 50 times faster when ``cond(J)`` is 1e2 to 1e3, and about 10 times faster at
    ``n = 40``, where QR is cheap (all on a CPU in float64, for a step with damping 1e-4 to 1e-2).
    It needs a model that has the Jacobian (:meth:`piazzi.LocalQuadraticModel.from_jacobian`); a model with only
    ``H`` makes the solve raise a :class:`ValueError`. It uses LSMR from `torchsparsegradutils`_, which needs the
    optional dependency (``pip install "piazzi[sparse]"``).

    Uniform damping (``damping="identity"``) is LSMR's own ``damp``. Otherwise the columns of ``J`` are scaled by
    ``1 / sqrt(damping)`` (with no copy of ``J``), which makes the damping uniform. The step is inexact, as with
    :func:`piazzi.cg_solver`: a Gauss-Newton or Levenberg-Marquardt step is checked by the line search or the gain
    ratio. Every solve starts from zero, since each damping value is a different problem.

    The tolerances are tight by default because the accuracy of the step is the accuracy of the fit: on the NIST
    benchmark, ``1e-10`` solves exactly the runs that the normal equations solve (52 and 45 of 54 for ``lm`` and
    ``gn``), where LSMR's usual ``1e-6`` loses digits on the ill-conditioned problems and solves 35 and 29. Loosen
    them for a large problem whose fit does not need that, as for :func:`piazzi.cg_solver`.

    Args:
        atol (float, optional): LSMR's ``atol``, for a problem whose residual is nearly zero.
            Default: ``1e-10``
        btol (float, optional): LSMR's ``btol``, the relative tolerance on the residual. Default: ``1e-10``
        conlim (float, optional): stop when the estimated condition number of the damped matrix exceeds this; ``0``
            switches the test off, since the damping already regularises. Default: ``0.0``
        max_iter (int, optional): maximum number of LSMR iterations per solve, as for :func:`piazzi.cg_solver`. In
            exact arithmetic ``n`` would do, but with rounding an ill-conditioned problem needs a few hundred
            more (``n`` iterations leave a step 90 % off on a ``J`` of condition number 1e3). Default: ``500``

    Returns:
        LinearSolver: ``solver(model, damping) -> d``, for the ``linear_solver`` argument of
        :func:`piazzi.gauss_newton`, also selected by ``linear_solver="lsmr"`` (with these defaults).

    .. _torchsparsegradutils: https://github.com/cai4cai/torchsparsegradutils
    """
    if not (atol >= 0 and btol >= 0 and conlim >= 0):
        raise ValueError(f"atol, btol and conlim must be non-negative, got {atol!r}, {btol!r} and {conlim!r}")
    if max_iter < 1:
        raise ValueError(f"max_iter must be at least 1, got {max_iter!r}")
    try:
        from torchsparsegradutils.utils import lsmr
    except ImportError as err:
        raise ImportError(
            'lsmr_solver needs torchsparsegradutils: pip install "piazzi[sparse]", '
            "or pass another linear_solver (for example piazzi.qr_solver)"
        ) from err
    return _LSMRSolver(lsmr, atol, btol, conlim, max_iter)


class _LSMRSolver:
    """The solver of :func:`lsmr_solver`: a callable that says in ``requires`` what it needs from the model."""

    requires = frozenset({"J"})

    def __init__(self, lsmr: Callable, atol: float, btol: float, conlim: float, max_iter: int):
        self.lsmr, self.atol, self.btol, self.conlim, self.max_iter = lsmr, atol, btol, conlim, max_iter

    def __call__(self, model: LocalQuadraticModel, damping: torch.Tensor) -> torch.Tensor:
        J, r = model.J, model.r
        assert J is not None and r is not None  # the model has the "J" capability: `requires` says so
        n = J.shape[1]
        if bool((damping == damping[0]).all()):  # uniform damping: LSMR's own `damp`, and it takes J as it is
            scale = None
            damp = float(damping[0].sqrt())
            A, Armat = J, None
        else:  # d = y / scale makes the damping of y uniform; J is not copied, only its products are scaled
            scale = damping.clamp(min=torch.finfo(damping.dtype).tiny).sqrt()
            damp = 1.0
            Jt = torch.adjoint(J)  # what lsmr itself does for a tensor: it also works for a CSR matrix
            A, Armat = (lambda v: J.matmul(v / scale)), (lambda u: Jt.matmul(u) / scale)
        y, _ = self.lsmr(
            A,
            -r,
            Armat=Armat,
            n=n,
            damp=damp,
            atol=self.atol,
            btol=self.btol,
            conlim=self.conlim,
            maxiter=self.max_iter,
        )
        return y if scale is None else y / scale


def resolve_linear_solver(linear_solver: LinearSolver | str | None) -> LinearSolver | None:
    """A solver given by name (``"dense"``, ``"cg"``, ``"qr"`` or ``"lsmr"``) as a callable; others as they are."""
    if linear_solver is None or callable(linear_solver):
        return linear_solver
    named = {"dense": lambda: dense_solver, "cg": cg_solver, "qr": qr_solver, "lsmr": lsmr_solver}
    if linear_solver not in named:
        raise ValueError(f"linear_solver must be a callable, None or one of {sorted(named)}, got {linear_solver!r}")
    return named[linear_solver]()
