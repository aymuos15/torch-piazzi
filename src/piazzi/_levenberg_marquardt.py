"""Levenberg-Marquardt: the damped step and Nielsen's damping update, a strategy of the trust-region loop.

:func:`piazzi.gauss_newton` (``method="lm"``) runs :class:`LevenbergMarquardt` in the loop of
:mod:`piazzi._trust_region` with the damped solves of :class:`piazzi._damped_solve.DampedSolver`. The damping updates
are functions of numbers or tensors with one entry per problem (:func:`damping_after_accept`,
:func:`damping_after_reject`), shared with the vectorised phases of batched runs, which hand a problem that meets a
rule they do not implement to its generator, resumed from a :class:`LevenbergMarquardtResume`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from ._damped_solve import DampedSolver, marquardt_diagonal
from ._local_quadratic_model import LocalQuadraticModel
from ._requests import SYSTEM, VALUE
from ._stopping import (
    accept_trial,
    below_noise,
    function_change_small,
    gain_ratio,
    maximum,
    minimum,
    relative_step_small,
    rounding_noise,
    trial_small,
    unmoved,
)
from ._tensors import LINALG_ERROR, lane, transfer
from ._trust_region import Resume, Step, Trial, predicted_decrease

__all__ = [
    "LevenbergMarquardt",
    "LevenbergMarquardtPhases",
    "LevenbergMarquardtResume",
    "damping_after_accept",
    "damping_after_reject",
]


def damping_after_accept(lam: Any, rho: Any, floor: Any) -> Any:
    """Nielsen's update of Levenberg-Marquardt's damping after a trial accepted with gain ratio ``rho``.

    ``lam * max(1/3, 1 - (2 rho - 1)^3)``, but never below ``min(lam, floor)``. Floats or tensors of shape ``(B,)``,
    as the rules of :mod:`piazzi._stopping`.
    """
    return maximum(minimum(lam, floor), lam * maximum(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3))


def damping_after_reject(lam: Any, increased: Any, cap: Any) -> Any:
    """Levenberg-Marquardt's damping after a rejection: ``increased``, at most ``cap``, and never below ``lam``."""
    return maximum(lam, minimum(increased, cap))


def damping_cap(ridge_cap: float, diag_max: Any, seen_max: Any) -> Any:
    """The largest damping of Marquardt's ``D``: ``ridge_cap / max(diag_max, seen_max, 1e-300)``.

    ``ridge_cap`` is the largest ridge that ``H + ridge * D`` can hold; ``diag_max`` and ``seen_max`` are the largest
    current and remembered curvatures (floats, or tensors with one entry per problem).
    """
    return ridge_cap / maximum(maximum(diag_max, seen_max), 1e-300)


@dataclass
class LevenbergMarquardtResume:
    """The state of a Levenberg-Marquardt run without bounds at the start of an iteration, from which it continues.

    What the vectorised phases of a batched run (:class:`LevenbergMarquardtPhases`) hand to the generator of a problem
    that meets a rule they leave to it: the run continues from there, as the uninterrupted generator would have.

    Attributes:
        loop (Resume): the state of the trust-region loop.
        lam (float): the damping. nu (float): its growth factor after a rejection.
        curvature_seen (Tensor, optional): with Marquardt damping, the largest ``diag(H)`` seen so far.
        pred_first (float): the predicted decrease of the first trial from the current point (``inf`` if unknown).
        first_x (Tensor, optional): that trial's point.
        step (Tensor, optional): the step of the next trial, already solved for (capped), in place of the solve.
        point (Tensor, optional): with ``step``, the trial point that it gives (flat): the point that was evaluated.
        n_system (int): the evaluations of the system so far. n_fun (int): the value-only ones.
        recorded_best (tuple, optional): the lowest finite loss evaluated so far and its point, ``(x, loss)``.
    """

    loop: Resume
    lam: float
    nu: float
    curvature_seen: torch.Tensor | None
    pred_first: float
    first_x: torch.Tensor | None
    step: torch.Tensor | None
    point: torch.Tensor | None
    n_system: int
    n_fun: int
    recorded_best: tuple[torch.Tensor, torch.Tensor] | None


class LevenbergMarquardt:
    """The damped step and Nielsen's damping update, for :func:`piazzi._trust_region.trust_region`.

    ``solver`` gives the damped solves and the Gauss-Newton step that judges the distance; ``tau`` sets the initial
    damping (relative to ``max(diag H)`` for identity damping); ``bounded`` says that the loop projects the steps onto
    bounds; ``resume`` continues a run handed off by the vectorised phases.
    """

    def __init__(self, solver: DampedSolver, *, tau: float, bounded: bool, resume: LevenbergMarquardtResume | None):
        self.solver, self.tau, self.bounded = solver, tau, bounded
        self.lam, self.nu = 0.0, 2.0
        self.x = torch.empty(0)
        self.mc: LocalQuadraticModel | None = None
        self.d = self.damp = torch.empty(0)  # the last step and the damping vector that it was solved with
        # Whether this trial, and the next, is the lightly damped Gauss-Newton step, and whether it has been tried
        # from the current point (see step_rejected).
        self.gn_trial = self.try_gn = self.gn_tried = False
        self.gn_lam = 0.0  # the damping of the last Gauss-Newton trial
        self.ridge_cap = solver.solve_info.max / 8.0  # the largest ridge that H + ridge * D can hold
        # The smallest damping that worked after a failed solve, relative to curvature_unit: a failure shows that
        # the damping is lost in the rounding of the solve, so accepted steps stop lowering it below this level.
        # Without a failure there is no floor: a fixed one (eps * curvature) over-damps the small-curvature coordinates
        # of badly scaled problems.
        self.floor_ratio = 0.0
        self.forget_first()
        # A step solved before a hand-off, and its trial point, used in place of the solve.
        self.injected: tuple[torch.Tensor, torch.Tensor] | None = None
        if resume is not None:
            self.lam, self.nu = resume.lam, resume.nu
            if resume.step is not None:
                assert resume.point is not None  # given with the step
                self.injected = resume.step, resume.point
            self.pred_first, self.first_x = resume.pred_first, resume.first_x

    def forget_first(self):
        # Evidence from the first trial at the current point. A failed first solve leaves it unset, so a later,
        # more heavily damped trial cannot establish convergence from its small prediction. The first trial's
        # point is kept, and whether it left x unmoved is found out on the first rejection that asks.
        self.pred_first: float = math.inf
        self.first_x: torch.Tensor | None = None
        self.first_unmoved: bool | None = None
        self.gn_checked: bool | None = None
        self.gn_pred: float | None = None

    def curvature_unit(self, mc):
        """What ``lam`` multiplies: ``max(diag H)`` for identity damping, 1 for Marquardt damping (``D = diag H``)."""
        return self.solver.curvature_scale(mc, "max") if self.solver.damping == "identity" else 1.0

    def lam_floor(self, mc):
        return self.floor_ratio * self.curvature_unit(mc) if self.floor_ratio > 0 else 0.0  # no read without a floor

    def raised_damping(self, mc, lam, nu, *, solve_failed=False):
        # Bound lam * max(D) so repeated rejections cannot overflow the solve dtype; never lower
        # an initial ridge already above the cap. A zero initial ridge can grow after a failed solve,
        # which jumps at least to the rounding level of the solve: less changes nothing in H + lam D.
        solver, info = self.solver, self.solver.solve_info
        if solver.damping == "identity":
            cap = self.ridge_cap / 1.0
        else:
            cap = damping_cap(self.ridge_cap, mc.diag().max().item(), solver.curvature_seen_max())
        increased = lam * nu
        if solve_failed:
            increased = max(increased, info.eps * self.curvature_unit(mc), info.tiny)
        return damping_after_reject(lam, increased, cap)

    def start(self, mc):
        self.lam = self.tau * self.curvature_unit(mc)

    def linearise(self, x, model, box, box_free, g_max):
        # The state that the solves read: the model, the bounds and the pinned coordinates.
        self.solver.linearise(model, box, box_free, g_max)
        self.x, self.mc = x, model

    def compute_step(self, first):
        mc, solver = self.mc, self.solver
        assert mc is not None  # set by linearise
        self.gn_trial, self.try_gn = self.try_gn, False
        try:
            # The damping of the full model: the pinned diagonal is no curvature to remember. The Gauss-Newton
            # trial has the light ridge of the distance checks, relative to the current curvature.
            if self.gn_trial:
                self.gn_tried = True
                identity = solver.damping == "identity"
                self.gn_lam = solver.check_ridge * (solver.curvature_scale(mc, "mean") if identity else 1.0)
                damp = solver.damping_vector(mc, self.gn_lam, current=True)
            else:
                damp = solver.damping_vector(mc, self.lam)
            if self.injected is not None:
                # Solved with this damping before the hand-off: the trial point is the one evaluated then.
                (d, point), self.injected = self.injected, None
                self.d, self.damp = d, damp
                return Step(d, x=point, s=d)
            tol = solver.tolerance
            d = solver.pinned_solve(lambda m, damp=damp, tol=tol: solver.solve_damped(m, damp, tol))
        except LINALG_ERROR:
            return None
        self.d, self.damp = d, damp
        return Step(d)

    def step_invalid(self, give_up):
        mc, info = self.mc, self.solver.solve_info
        assert mc is not None  # set by linearise
        next_lam = self.raised_damping(mc, self.lam, self.nu, solve_failed=True)
        if give_up or next_lam == self.lam:
            return "damped linear solve failed"
        self.floor_ratio = max(self.floor_ratio, next_lam / max(self.curvature_unit(mc), info.tiny))
        self.lam, self.nu = next_lam, self.nu * 2.0
        return None

    def step_accepted(self, trial: Trial):
        mc, x, d, mc_new, solver = self.mc, self.x, self.d, trial.model, self.solver
        assert mc is not None and mc_new is not None  # set by linearise, and evaluated by the loop
        # The damping follows the decrease against the prediction for the unprojected step, as in Ceres, with the
        # loss of the accepted point as the system gives it.
        rho = (trial.f_val - trial.fn) / max(trial.pred_path, 1e-20) if self.bounded else trial.rho
        lam = damping_after_accept(self.lam, rho, self.lam_floor(mc_new))
        if self.gn_trial:
            # The damping had grown out of the scale of the step, and the lightly damped step was good: back to
            # that light damping, from which the gain ratio takes it up again where the model is not.
            lam = max(self.lam_floor(mc_new), self.gn_lam)
        self.lam, self.nu, self.gn_tried = lam, 2.0, False
        self.forget_first()
        converged = False
        if solver.short(solver.feasible(d), x):
            # The damped step is short, which may only mean that lam is large: the undamped
            # Gauss-Newton step from the same point (one extra solve, no evaluation, unless
            # the damping is light) is what estimates the distance to the minimiser. Without
            # a Gauss-Newton descent step there is no such estimate, and no convergence.
            # With light damping (at most 1e-3 of the curvature on every coordinate), the damped step
            # is already the Gauss-Newton step to within 0.1 %: no separate Gauss-Newton solve needed.
            # Without the diagonal of H there is no per-coordinate curvature to compare with: never lightly damped.
            lightly_damped = (
                not solver.inexact_linear and mc.has_diag and bool((self.damp <= 1e-3 * mc.diag().abs()).all())
            )
            d_gn = solver.descent_or_none(mc.g, d) if lightly_damped else solver.gauss_newton_step(solver.pinned)
            converged = d_gn is not None and solver.short(solver.feasible(d_gn), x)
        return converged, None

    def step_rejected(self, trial: Trial):
        mc, x, fn, f_val, dtype, solver = self.mc, self.x, trial.fn, trial.f_val, trial.dtype, self.solver
        assert mc is not None  # set by linearise
        if trial.first:
            # The prediction of the first trial from this point: rejections raise lam and shrink later
            # predictions, which must not pass for convergence far from a minimiser. The first trial is damped,
            # so its size alone does not estimate the distance to the minimiser: when it leaves x unmoved, the
            # Gauss-Newton step is checked as well, once.
            self.forget_first()
            self.pred_first, self.first_x = trial.pred_first, trial.x_first
        # A repeated trial point costs a solve but no evaluation, and does not count as a rejection while the
        # damping can still grow: from a damping far below the rounding of H + lam D (an accepted step lowers lam
        # by up to 3) the run spent max_rejections on the same point and ended "too many rejected steps in a
        # row". Jumping to the rounding level instead would skip dampings that the old scan tried, on which the
        # path of a far start can depend abruptly (MGH10 with tau=1e-20 in notebooks/nist_strd.ipynb).
        lam_before = self.lam
        self.lam = self.raised_damping(mc, self.lam, self.nu)
        self.nu *= 2.0
        # A repeated point that the line search ran from counts: the search costs evaluations, and without the
        # count a corner that clips every step to the same point would search at every iteration until lam
        # reached its cap.
        counts = not (trial.repeated and not trial.searched and self.lam > lam_before)
        if self.first_x is not None and math.isfinite(fn):
            if self.first_unmoved is None:  # x is unchanged since the first trial
                self.first_unmoved = unmoved(solver.manifold, x, self.first_x)
            if self.first_unmoved:
                if self.gn_checked is None:
                    self.gn_checked = solver.gauss_newton_unmoved(solver.pinned, x)
                if self.gn_checked:
                    return counts, (True, "step below the resolution of x")
        # With bounds, the magnitudes: a projected step can be predicted to go up, which is no small decrease.
        bounded = self.bounded
        if below_noise(abs(self.pred_first) if bounded else self.pred_first, fn, f_val, dtype):
            # The damped first trial's prediction may be small only because lam is large:
            # the undamped Gauss-Newton step's prediction must be below the noise too.
            if self.gn_pred is None:  # without a Gauss-Newton descent step, no evidence (inf)
                d_gn = solver.gauss_newton_step(solver.pinned)
                self.gn_pred = math.inf if d_gn is None else predicted_decrease(mc, solver.feasible(d_gn))
            if below_noise(abs(self.gn_pred) if bounded else self.gn_pred, fn, f_val, dtype):
                return counts, (True, "predicted decrease below rounding noise")
        # A trial that the model puts below the rounding noise, and whose loss did not measurably change, is too
        # short to measure anything: raising the damping again only shortens the next one, and the run would
        # spend its rejections there, at a minimiser or not. Try the lightly damped Gauss-Newton step instead,
        # once from this point (one more solve and one value evaluation).
        noise = rounding_noise(f_val, dtype)
        if self.gn_trial:
            # The lightly damped Gauss-Newton step, a descent step, failed too, and its loss is within the rounding
            # noise of the current one: neither the damped steps (too short to measure) nor the step of the model
            # itself change the loss measurably. A step that changes it measurably, up or down, is no such
            # evidence (from a far start it overshoots), nor is an uphill one.
            moved_by_noise = trial.moved and math.isfinite(fn) and abs(fn - f_val) <= noise
            if moved_by_noise and torch.dot(mc.g, trial.s).item() < 0:
                return counts, (True, "Gauss-Newton step below rounding noise")
        elif not self.gn_tried and math.isfinite(fn) and abs(trial.pred) <= noise and fn <= f_val + noise:
            self.try_gn = True
        return counts, None


# The stage of a problem in the vectorised phases: its step to compute, its trial waiting for its evaluation, an
# accepted value-only trial waiting for its system, or its start waiting for its first evaluation.
_STEP, _TRIAL, _CONFIRM, _START = range(4)


@dataclass
class _PhasePoint:
    """Each problem's current point (flat, the dtype of ``x0``), its loss and model, and its iteration."""

    x: torch.Tensor
    f: torch.Tensor  # (B,), the dtype of the system's losses
    f_val: torch.Tensor  # the same in float64, on the CPU: what the decisions read
    g: torch.Tensor  # (B, n), on the solve side
    H: torch.Tensor  # (B, n, n), on the solve side
    fresh: torch.Tensor  # a model not yet checked
    it: torch.Tensor


@dataclass
class _PhaseDamping:
    """Each problem's Levenberg-Marquardt state.

    The damping, its growth factor, Marquardt's memory of the curvature, the rejections in a row, the last rejected
    trial, and the first trial from the current point.
    """

    lam: torch.Tensor
    nu: torch.Tensor
    seen: torch.Tensor  # (B, n), on the solve side; -inf until the first step
    rejections: torch.Tensor
    has_rejected: torch.Tensor
    rejected_x: torch.Tensor
    rejected_d: torch.Tensor
    rejected_f: torch.Tensor  # in float64
    rejected_by_system: torch.Tensor  # whether that loss came from the system (else from value_fun)
    has_first: torch.Tensor
    pred_first: torch.Tensor
    first_x: torch.Tensor


@dataclass
class _PhaseTrial:
    """Each problem's current trial.

    Its point, step and damping, the decrease predicted and the size of its step, whether it evaluates the system, and
    the gain ratio and loss that its acceptance saw.
    """

    x: torch.Tensor
    d: torch.Tensor
    damp: torch.Tensor
    pred: torch.Tensor
    step_max: torch.Tensor
    system: torch.Tensor
    rho: torch.Tensor
    fn_tested: torch.Tensor


@dataclass
class _PhaseKept:
    """The replies of each problem's current iteration, which a handed-off problem's generator asks for again.

    Its trial's, and the system's at an accepted value-only trial; losses in float64.
    """

    trial_loss: torch.Tensor
    trial_g: torch.Tensor
    trial_H: torch.Tensor
    confirm_loss: torch.Tensor
    confirm_g: torch.Tensor
    confirm_H: torch.Tensor


@dataclass
class _PhaseRecord:
    """Each problem's counts and lowest loss evaluated (with its point, and whether the system gave it).

    ``at_start`` holds their values at the start of the current iteration, from which a handed-off generator counts
    again.
    """

    n_system: torch.Tensor
    n_fun: torch.Tensor
    best_val: torch.Tensor
    best_loss: torch.Tensor
    best_by_system: torch.Tensor
    best_x: torch.Tensor
    at_start: dict[str, torch.Tensor]


class LevenbergMarquardtPhases:
    """Levenberg-Marquardt without bounds as vectorised phases (:class:`piazzi._batch_driver.PhaseProgram`).

    The problems that are at the same stage advance together, on tensors with one row per problem, with the rules of
    :func:`piazzi._trust_region.trust_region` and :class:`LevenbergMarquardt` for the common path: the damped step (one
    batched LU), the acceptance test (``accept_trial``, ``gain_ratio``, ``trial_small``), Nielsen's damping updates
    (:func:`damping_after_accept`, :func:`damping_after_reject`), the convergence test of a lightly damped short step,
    and the stops on a non-finite start or model, a zero gradient, ``gtol``, ``ftol``, ``max_iter`` and
    ``max_rejections``. A problem whose iteration needs a rule that is not implemented here is handed to its generator,
    resumed at the start of that iteration (:meth:`_hand_off`): a damping beyond the largest number of the solve dtype,
    a failed or non-finite solve (raising the damping and its floor), a step that does not move ``x`` or repeats the
    last rejected point, a short step that is not lightly damped, and the evidence at a minimiser after a rejection
    (the Gauss-Newton check, the noise-floor verdicts, the Gauss-Newton trial).

    The state is on the CPU (points in the dtype of ``x0``, decisions in float64) and on the solve side (``g``, ``H``,
    the steps and dampings, in ``solve_dtype``). ``settings`` are the keyword arguments of :func:`piazzi.gauss_newton`
    with their defaults.
    """

    # The options of piazzi.gauss_newton that the phases implement (with lm, the line-search ones are unused): any other
    # (bounds, a callback, inexact solves, a linear solver other than the dense one, ...) runs the generators.
    OPTIONS = frozenset(
        {
            "method",
            "max_iter",
            "max_step",
            "step_tol",
            "ftol",
            "gtol",
            "xtol",
            "tau",
            "max_rejections",
            "damping",
            "c1",
            "max_backtracks",
            "max_line_search_iter",
            "gn_ridge",
            "line_search",
            "gll_memory",
            "zh_eta",
        }
    )

    def __init__(
        self,
        driver,
        x: torch.Tensor,
        *,
        manifold,
        has_value_fun: bool,
        solve_device: str | torch.device,
        solve_dtype: torch.dtype,
        settings: dict[str, Any],
    ):
        self.driver, self.manifold, self.has_value_fun = driver, manifold, has_value_fun
        self.max_iter, self.max_step, self.step_tol = settings["max_iter"], settings["max_step"], settings["step_tol"]
        self.ftol, self.gtol, self.xtol, self.tau = (
            settings["ftol"],
            settings["gtol"],
            settings["xtol"],
            settings["tau"],
        )
        self.max_rejections, self.marquardt = settings["max_rejections"], settings["damping"] == "marquardt"
        self.solve_max = torch.finfo(solve_dtype).max
        self.ridge_cap = self.solve_max / 8.0
        batch = x.shape[0]
        self.n = x.shape[1] if manifold is None else manifold.tangent_size(x[0])
        self.everyone = driver.rows(torch.arange(batch))
        f64 = torch.float64
        self.stage = torch.full((batch,), _START, dtype=torch.long)
        # The dtypes of the system's losses (set by the first reply) and of value_fun's, which may differ: the losses of
        # either kind are kept in float64 (which holds both) and handed back in their own dtype.
        self.loss_dtype = self.value_dtype = torch.float64
        g = torch.zeros(batch, self.n, dtype=solve_dtype, device=solve_device)
        H = torch.zeros(batch, self.n, self.n, dtype=solve_dtype, device=solve_device)
        self.point = _PhasePoint(
            x=x,
            f=torch.empty(0),
            f_val=torch.zeros(batch, dtype=f64),
            g=g,
            H=H,
            fresh=torch.ones(batch, dtype=torch.bool),
            it=torch.zeros(batch, dtype=torch.long),
        )
        self.lm = _PhaseDamping(
            lam=torch.zeros(batch, dtype=f64),
            nu=torch.full((batch,), 2.0, dtype=f64),
            seen=torch.full((batch, self.n), -math.inf, dtype=solve_dtype, device=solve_device),
            rejections=torch.zeros(batch, dtype=torch.long),
            has_rejected=torch.zeros(batch, dtype=torch.bool),
            rejected_x=x.clone(),
            rejected_d=torch.zeros_like(g),
            rejected_f=torch.zeros(batch, dtype=f64),
            rejected_by_system=torch.zeros(batch, dtype=torch.bool),
            has_first=torch.zeros(batch, dtype=torch.bool),
            pred_first=torch.full((batch,), math.inf, dtype=f64),
            first_x=x.clone(),
        )
        self.trial = _PhaseTrial(
            x=x.clone(),
            d=torch.zeros_like(g),
            damp=torch.zeros_like(g),
            pred=torch.zeros(batch, dtype=f64),
            step_max=torch.zeros(batch, dtype=f64),
            system=torch.zeros(batch, dtype=torch.bool),
            rho=torch.zeros(batch, dtype=f64),
            fn_tested=torch.zeros(batch, dtype=f64),
        )
        self.kept = _PhaseKept(
            trial_loss=torch.zeros(batch, dtype=f64),
            trial_g=torch.zeros_like(g),
            trial_H=torch.zeros_like(H),
            confirm_loss=torch.zeros(batch, dtype=f64),
            confirm_g=torch.zeros_like(g),
            confirm_H=torch.zeros_like(H),
        )
        self.record = _PhaseRecord(
            n_system=torch.zeros(batch, dtype=torch.long),
            n_fun=torch.zeros(batch, dtype=torch.long),
            best_val=torch.full((batch,), math.inf, dtype=f64),
            best_loss=torch.full((batch,), math.nan, dtype=f64),
            best_by_system=torch.zeros(batch, dtype=torch.bool),
            best_x=x.clone(),
            at_start={},
        )

    # The program, as the driver runs it.

    def start(self):
        return [(SYSTEM, self.everyone, self.point.x)]

    def requests(self, live):
        self._step(live.where(self.stage[live.idx] == _STEP))
        stage = self.stage[live.idx]
        trial, confirm = stage == _TRIAL, stage == _CONFIRM
        system_trial = self.trial.system[live.idx]
        systems, values = live.where((trial & system_trial) | confirm), live.where(trial & ~system_trial)
        out = []
        if len(systems):
            out.append((SYSTEM, systems, systems.take(self.trial.x)))
        if len(values):
            out.append((VALUE, values, values.take(self.trial.x)))
        return out

    def receive(self, rows, reply):
        if not self.point.f.numel():  # the first reply, of the system at x0: the dtype of its losses
            self.loss_dtype, self.point.f = reply.loss.dtype, torch.zeros(self.point.x.shape[0], dtype=reply.loss.dtype)
        if reply.kind == VALUE:
            self.value_dtype = reply.loss.dtype
        stage = self.stage[rows.idx]
        starting = stage == _START
        points = torch.where(starting[:, None], rows.take(self.point.x), rows.take(self.trial.x))
        self._record(rows, points, reply.loss, reply.kind == SYSTEM)
        (self.record.n_system if reply.kind == SYSTEM else self.record.n_fun)[rows.idx] += 1
        if bool(starting.any()):
            self._begin(rows.where(starting), reply.where(starting))
        trial = stage == _TRIAL
        if bool(trial.any()):
            t, tr = rows.where(trial), reply.where(trial)
            self._keep(t, tr, "trial")
            self._judge(t, tr)
        confirm = stage == _CONFIRM
        if bool(confirm.any()):
            c, cr = rows.where(confirm), reply.where(confirm)
            self._keep(c, cr, "confirm")
            self._accept(c, c.take(self.trial.fn_tested), lane(cr.loss), cr)

    def columns(self):
        none = ~torch.isfinite(self.record.best_val)
        driver, batch = self.driver, self.point.x.shape[0]
        return {
            "x": self.point.x.clone(),
            "fun": self.point.f.clone(),
            "aux": [None] * batch,
            "n_iter": driver.n_iter,
            "n_fun_grad": torch.zeros(batch, dtype=torch.long),
            "n_fun": self.record.n_fun,
            "n_system": self.record.n_system,
            "converged": driver.converged,
            "message": driver.messages,
            "n_linear_iter": torch.zeros(batch, dtype=torch.long),
            "recorded_best_x": self.record.best_x.masked_fill(none[:, None], math.nan),
            "recorded_best_fun": self.record.best_loss.masked_fill(none, math.nan).to(self.loss_dtype),
        }

    # The phases.

    def _begin(self, rows, reply):
        """The start: the loss and model at ``x0``, the stops at the start, and the initial damping."""
        rows.put(self.point.f, reply.loss)
        rows.put(self.point.f_val, lane(reply.loss))
        rows.put(self.point.g, reply.g)
        rows.put(self.point.H, reply.H)
        not_finite = ~torch.isfinite(rows.take(self.point.f_val))
        self.driver.finish(rows.where(not_finite), False, "objective is not finite at x0", 0)
        if self.n == 0:
            self.driver.finish(rows.where(~not_finite), True, "no free parameters", 0)
            return
        # tau times what lam multiplies: max(diag H) for identity damping, 1 for Marquardt's.
        unit = 1.0 if self.marquardt else lane(rows.take(self.point.H).diagonal(dim1=-2, dim2=-1).amax(-1))
        rows.put(self.lm.lam, self.tau * unit)
        rows.put(self.stage, _STEP)

    def _step(self, rows):
        """Check the new models, then solve each problem's damped step and make its trial point (``compute_step``).

        As in the generator's loop, ``max_iter`` ends a run before the model of its last point is checked.
        """
        out = rows.where(rows.take(self.point.it) >= self.max_iter)
        self.driver.finish(out, False, "max_iter reached", self.max_iter)
        rows = self._check_new_models(rows.where(rows.take(self.point.it) < self.max_iter))
        # The counts and the lowest loss at the start of the iteration, for a hand-off in it (from here on).
        for name in ("n_system", "n_fun", "best_val", "best_loss", "best_by_system", "best_x"):
            self.record.at_start.setdefault(name, getattr(self.record, name).clone())[rows.idx] = rows.take(
                getattr(self.record, name)
            )
        # A damping beyond the solve dtype, which the generator rescales (lam * max(D) stays finite) and a cast here
        # would turn into inf: its rule.
        self._hand_off(rows.where(rows.take(self.lm.lam) > self.solve_max), with_step=False)
        rows = rows.where(rows.take(self.lm.lam) <= self.solve_max)
        if not len(rows):
            return
        g, H = rows.take(self.point.g), rows.take(self.point.H)
        lam = transfer(rows.take(self.lm.lam), g.device, g.dtype)[:, None]
        if self.marquardt:  # MINPACK: the largest curvature seen so far
            seen, diag, _ = marquardt_diagonal(H.diagonal(dim1=-2, dim2=-1), rows.take(self.lm.seen))
            rows.put(self.lm.seen, seen)
            damp = lam * diag
        else:
            damp = lam.expand_as(g)
        d, info = torch.linalg.solve_ex(H + torch.diag_embed(damp), -g)
        d_max = d.abs().amax(-1)
        d = d * torch.clamp(self.max_step / torch.clamp(d_max, min=1e-12), max=1.0)[:, None]
        solved = ((info == 0) & torch.isfinite(d_max)).cpu()
        rows.put(self.trial.d, d)
        rows.put(self.trial.damp, damp)
        rows.put(self.trial.pred, lane(-((g * d).sum(-1) + 0.5 * (d * (H @ d[..., None])[..., 0]).sum(-1))))
        rows.put(self.trial.step_max, lane(d.abs().amax(-1)))
        x, x_new = rows.take(self.point.x), self._retract(rows.take(self.point.x), d.to("cpu"))
        rows.put(self.trial.x, x_new)
        moved = (x_new != x).any(-1)
        repeated = moved & rows.take(self.lm.has_rejected) & (x_new == rows.take(self.lm.rejected_x)).all(-1)
        self._hand_off(rows.where(~solved), with_step=False)  # the generator raises the damping and its floor
        self._hand_off(rows.where(solved & (~moved | repeated)), with_step=True)
        rows = rows.where(solved & moved & ~repeated)
        rows.put(self.trial.system, (rows.take(self.lm.rejections) == 0) | (not self.has_value_fun))
        rows.put(self.stage, _TRIAL)

    def _check_new_models(self, rows):
        """The checks at a new point: a finite model, a zero gradient, ``gtol``. Returns the problems that go on."""
        fresh = rows.where(rows.take(self.point.fresh))
        if len(fresh):
            g, H = fresh.take(self.point.g), fresh.take(self.point.H)
            finite = (torch.isfinite(g).all(-1) & torch.isfinite(H).flatten(1).all(-1)).cpu()
            it = fresh.take(self.point.it)
            self.driver.finish(fresh.where(~finite), False, "gradient or curvature is not finite", it[~finite])
            g_max = lane(g.abs().amax(-1))
            zero = finite & (g_max == 0)
            self.driver.finish(fresh.where(zero), True, "gradient is zero", it[zero])
            if self.gtol > 0:
                small = finite & (g_max != 0) & (g_max <= self.gtol)
                self.driver.finish(fresh.where(small), True, "gradient below gtol", it[small])
            fresh.put(self.point.fresh, False)
        return rows.where(~self.driver.done[rows.idx])

    def _judge(self, rows, reply):
        """The acceptance test of each trial, on its loss (``trust_region``'s, with ``min_gain = 0``)."""
        fn, f_val, pred = lane(reply.loss), rows.take(self.point.f_val), rows.take(self.trial.pred)
        noise = rounding_noise(f_val, self.loss_dtype)
        rho = gain_ratio(f_val - fn, pred)
        small = trial_small(rows.take(self.trial.step_max), fn, f_val, noise, self.step_tol)
        ok = accept_trial(torch.ones_like(small), fn, f_val, pred, rho, small, 0.0)
        rows.put(self.trial.rho, rho)
        rows.put(self.trial.fn_tested, fn)
        system_trial = rows.take(self.trial.system)
        if reply.g is not None:
            take = ok & system_trial
            self._accept(rows.where(take), fn[take], fn[take], reply.where(take))
        rows.where(ok & ~system_trial).put(self.stage, _CONFIRM)  # an accepted value-only trial: its system next
        self._reject(rows.where(~ok), fn[~ok], reply.where(~ok))

    def _accept(self, rows, fn, f_next, reply):
        """Move each problem to its accepted trial (``step_accepted``).

        ``fn`` is the loss that the acceptance saw, ``f_next`` the system's.
        """
        lightly = (
            (rows.take(self.trial.damp) <= 1e-3 * rows.take(self.point.H).diagonal(dim1=-2, dim2=-1).abs())
            .all(-1)
            .cpu()
        )
        short = self._short(rows)
        gn_check = short & ~lightly  # the Gauss-Newton step must judge the distance: the generator's rule
        self._hand_off(rows.where(gn_check), with_step=True)
        keep = ~gn_check
        rows, fn, f_next, reply, short = rows.where(keep), fn[keep], f_next[keep], reply.where(keep), short[keep]
        if not len(rows):
            return
        stops = (
            short & ((rows.take(self.point.g) * rows.take(self.trial.d)).sum(-1) < 0).cpu()
        )  # a lightly damped descent step
        rows.put(
            self.lm.lam, damping_after_accept(rows.take(self.lm.lam), rows.take(self.trial.rho), 0.0)
        )  # no floor here
        rows.put(self.lm.nu, 2.0)
        ftol_hit = function_change_small(self.ftol, rows.take(self.point.f_val), fn)
        rows.put(self.point.x, rows.take(self.trial.x))
        rows.put(self.point.f, reply.loss)
        rows.put(self.point.f_val, f_next)
        rows.put(self.point.g, reply.g)
        rows.put(self.point.H, reply.H)
        for flags, value in ((self.lm.rejections, 0), (self.lm.has_rejected, False), (self.lm.has_first, False)):
            rows.put(flags, value)
        rows.put(self.point.fresh, True)
        self.point.it[rows.idx] += 1
        it = rows.take(self.point.it)
        self.driver.finish(rows.where(stops), True, "step below step_tol", it[stops])
        self.driver.finish(rows.where(~stops & ftol_hit), True, "function change below ftol", it[~stops & ftol_hit])
        rows.put(self.stage, _STEP)

    def _reject(self, rows, fn, reply):
        """Raise the damping after each rejected trial (``step_rejected``), or hand off on evidence at a minimiser."""
        if not len(rows):
            return
        first = rows.take(self.lm.rejections) == 0
        pred_first = torch.where(first, rows.take(self.trial.pred), rows.take(self.lm.pred_first))
        first_x = torch.where(first[:, None], rows.take(self.trial.x), rows.take(self.lm.first_x))
        has_first = first | rows.take(self.lm.has_first)
        f_val, finite = rows.take(self.point.f_val), torch.isfinite(fn)
        noise = rounding_noise(f_val, self.loss_dtype)
        # The evidence at a minimiser, which the generator weighs with solves of its own.
        evidence = has_first & finite & unmoved(self.manifold, rows.take(self.point.x), first_x, batch=True)
        evidence |= below_noise(pred_first, fn, f_val, self.loss_dtype)
        evidence |= (
            finite & (rows.take(self.trial.pred).abs() <= noise) & (fn <= f_val + noise)
        )  # the Gauss-Newton trial
        self._hand_off(rows.where(evidence), with_step=True)
        stay = ~evidence
        rows, reply = rows.where(stay), reply.where(stay)
        if not len(rows):
            return
        rows.put(self.lm.has_first, has_first[stay])
        rows.put(self.lm.pred_first, pred_first[stay])
        rows.put(self.lm.first_x, first_x[stay])
        if self.marquardt:
            diag_max = lane(rows.take(self.point.H).diagonal(dim1=-2, dim2=-1).amax(-1))
            cap = damping_cap(self.ridge_cap, diag_max, lane(rows.take(self.lm.seen).amax(-1)))
        else:
            cap = torch.full((len(rows),), self.ridge_cap / 1.0, dtype=torch.float64)
        lam = rows.take(self.lm.lam)
        rows.put(self.lm.lam, damping_after_reject(lam, lam * rows.take(self.lm.nu), cap))
        self.lm.nu[rows.idx] *= 2.0
        rows.put(self.lm.rejected_x, rows.take(self.trial.x))
        rows.put(self.lm.rejected_f, lane(reply.loss))
        rows.put(self.lm.rejected_by_system, reply.kind == SYSTEM)
        rows.put(self.lm.rejected_d, rows.take(self.trial.d))
        rows.put(self.lm.has_rejected, True)
        self.lm.rejections[rows.idx] += 1
        self.point.it[rows.idx] += 1
        out = rows.where(rows.take(self.lm.rejections) >= self.max_rejections)
        self.driver.finish(out, False, "too many rejected steps in a row", out.take(self.point.it))
        rows.put(self.stage, _STEP)

    # The hand-off to the generators.

    def _hand_off(self, rows, *, with_step: bool) -> None:
        """Hand each problem of ``rows`` to its generator, resumed at the start of its current iteration.

        With ``with_step``, the generator takes the step and trial point solved; the evaluations of that iteration
        answer its requests for them again.
        """
        for i in rows.tolist():
            state = self._resume_state(i, with_step)
            point, kept = self.trial.x[i].clone(), []
            if self.stage[i] in (_TRIAL, _CONFIRM):
                if bool(self.trial.system[i]):
                    kept.append(
                        (
                            SYSTEM,
                            point,
                            (
                                self._loss(self.kept.trial_loss, i, True),
                                self.kept.trial_g[i].clone(),
                                self.kept.trial_H[i].clone(),
                            ),
                        )
                    )
                else:
                    kept.append((VALUE, point, self._loss(self.kept.trial_loss, i, False)))
                if self.stage[i] == _CONFIRM:
                    confirm = (
                        self._loss(self.kept.confirm_loss, i, True),
                        self.kept.confirm_g[i].clone(),
                        self.kept.confirm_H[i].clone(),
                    )
                    kept.append((SYSTEM, point, confirm))
            self.driver.hand_off(i, state, kept)

    def _resume_state(self, i: int, with_step: bool) -> LevenbergMarquardtResume:
        """Problem ``i``'s state at the start of its current iteration, as its generator resumes from it."""
        rejected_f = self._loss(self.lm.rejected_f, i, bool(self.lm.rejected_by_system[i]))
        rejected = (self.lm.rejected_x[i].clone(), rejected_f, self.lm.rejected_d[i].clone())
        model = LocalQuadraticModel(self.point.f[i].clone(), self.point.g[i].clone(), self.point.H[i].clone())
        loop = Resume(
            self.point.x[i].clone(),
            self.point.f[i].clone(),
            None,
            model,
            int(self.point.it[i]),
            int(self.lm.rejections[i]),
            rejected if bool(self.lm.has_rejected[i]) else None,
        )
        start, has_first = self.record.at_start, bool(self.lm.has_first[i])
        best = math.isfinite(start["best_val"][i])
        return LevenbergMarquardtResume(
            loop,
            lam=float(self.lm.lam[i]),
            nu=float(self.lm.nu[i]),
            curvature_seen=self.lm.seen[i].clone() if self.marquardt else None,
            pred_first=float(self.lm.pred_first[i]) if has_first else math.inf,
            first_x=self.lm.first_x[i].clone() if has_first else None,
            step=self.trial.d[i].clone() if with_step else None,
            point=self.trial.x[i].clone() if with_step else None,
            n_system=int(start["n_system"][i]),
            n_fun=int(start["n_fun"][i]),
            recorded_best=(
                start["best_x"][i].clone(),
                self._loss(start["best_loss"], i, bool(start["best_by_system"][i])),
            )
            if best
            else None,
        )

    # Helpers.

    def _loss(self, losses: torch.Tensor, i: int, by_system: bool) -> torch.Tensor:
        """Problem ``i``'s loss in ``losses`` (kept in float64), in the dtype of the function that gave it."""
        return losses[i].to(self.loss_dtype if by_system else self.value_dtype)

    def _keep(self, rows, reply, which: str) -> None:
        """Keep the replies of this iteration's evaluations, for a hand-off later in it."""
        rows.put(getattr(self.kept, f"{which}_loss"), lane(reply.loss))
        if reply.g is not None:
            rows.put(getattr(self.kept, f"{which}_g"), reply.g)
            rows.put(getattr(self.kept, f"{which}_H"), reply.H)

    def _record(self, rows, points, losses, by_system: bool) -> None:
        """Note each evaluation's loss: the lowest finite one per problem and its point, the earliest on ties."""
        values = lane(losses)
        better = torch.isfinite(values) & (values < rows.take(self.record.best_val))
        if bool(better.any()):
            b = rows.where(better)
            b.put(self.record.best_val, values[better])
            b.put(self.record.best_loss, values[better])
            b.put(self.record.best_by_system, by_system)
            b.put(self.record.best_x, points[better])

    def _retract(self, points: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        d_x = transfer(d, points.device, points.dtype)
        return points + d_x if self.manifold is None else self.manifold.plus(points, d_x).reshape(points.shape)

    def _short(self, rows) -> torch.Tensor:
        """``step_small`` of each trial's step from its point (the trial point is the retracted step)."""
        small = rows.take(self.trial.step_max) < self.step_tol
        return small | relative_step_small(self.xtol, rows.take(self.point.x), rows.take(self.trial.x), batch=True)
