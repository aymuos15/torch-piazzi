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

__all__ = ["LinearSolver", "cg_solver", "dense_solver", "qr_solver"]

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

    requires = frozenset({"J"})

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


def resolve_linear_solver(linear_solver: LinearSolver | str | None) -> LinearSolver | None:
    """A solver given by name (``"dense"``, ``"cg"``, ``"qr"``) as a callable; a callable or ``None`` as it is."""
    if linear_solver is None or callable(linear_solver):
        return linear_solver
    named = {"dense": lambda: dense_solver, "cg": cg_solver, "qr": qr_solver}
    if linear_solver not in named:
        raise ValueError(f"linear_solver must be a callable, None or one of {sorted(named)}, got {linear_solver!r}")
    return named[linear_solver]()
