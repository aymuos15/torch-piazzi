"""Vectorised phases of Levenberg-Marquardt for batched runs: the common path for all problems at once.

A batched run (:mod:`piazzi._batched`) runs one generator of requests per problem, whose Python rules cost about
0.4 ms per problem and iteration whatever the evaluation costs. Here the problems that are at the same stage of
Levenberg-Marquardt without bounds advance together, in tensor operations on ``(B,)`` lanes (one entry per problem):
the damped solve (one batched LU), the trial point, its evaluation (one call per kind, as in the batched driver), the
acceptance test, Nielsen's damping update and the stopping tests. The rules themselves are the ones a single run uses,
written once for floats and tensors (:mod:`piazzi._stopping`, :func:`piazzi._gauss_newton.damping_after_accept` and
:func:`~piazzi._gauss_newton.damping_after_reject`).

The common path leaves out the rules that matter rarely and need state or solves of their own: a failed or non-finite
solve, a step that does not move ``x`` or repeats the last rejected point, the evidence at a minimiser that a damped
step cannot give (the Gauss-Newton check behind "step below the resolution of x", the noise-floor verdicts, the
Gauss-Newton trial), and a short step that is not lightly damped. A problem that reaches one of them is handed to its
own generator (:func:`piazzi.gauss_newton`), resumed at the start of that iteration
(:class:`piazzi._gauss_newton.LevenbergMarquardtResume`) with the step already solved and the evaluations already
made: the generator applies its rules from there and runs the problem to its end, and nothing is evaluated twice. A
problem in the phases may differ from its single-problem run in the last bits (batched reductions and solves), as any
batched run may.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable
from typing import Any

import torch

from ._gauss_newton import LevenbergMarquardtResume, damping_after_accept, damping_after_reject, gauss_newton
from ._local_quadratic_model import LocalQuadraticModel
from ._requests import SYSTEM, VALUE, Requests, requests_of
from ._results import OptimizeResult
from ._stopping import (
    RESOLUTION_ULPS,
    accept_trial,
    below_noise,
    function_change_small,
    gain_ratio,
    rounding_noise,
    trial_small,
)
from ._tensors import transfer
from ._trust_region import Resume

__all__ = ["PHASE_OPTIONS", "lm_phases"]

# The options of piazzi.gauss_newton that the phases implement; any other (bounds, a callback, inexact solves, a
# linear solver other than the dense one, ...) runs every problem in its generator.
PHASE_OPTIONS = frozenset(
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

_DEFAULTS = {
    name: p.default
    for name, p in inspect.signature(requests_of(gauss_newton)).parameters.items()
    if p.default is not p.empty
}

# Stages of a problem in the phases.
_STEP, _TRIAL, _CONFIRM, _START = 0, 1, 2, 3


class _Lanes:
    """The state of every problem in the phases, one row per problem."""

    def __init__(self, x: torch.Tensor, n_tangent: int, solve_device, solve_dtype):
        batch = x.shape[0]
        f64 = torch.float64
        self.x = x  # (B, N), the dtype of x0, on the CPU
        self.f = torch.empty(0)  # (B,), the loss dtype
        self.f_val = torch.zeros(batch, dtype=f64)
        self.g = torch.empty(batch, n_tangent, dtype=solve_dtype, device=solve_device)
        self.H = torch.empty(batch, n_tangent, n_tangent, dtype=solve_dtype, device=solve_device)
        self.seen = torch.full_like(self.g, -math.inf)  # Marquardt's largest diag(H) so far
        self.lam = torch.zeros(batch, dtype=f64)
        self.nu = torch.full((batch,), 2.0, dtype=f64)
        self.it = torch.zeros(batch, dtype=torch.long)
        self.rejections = torch.zeros(batch, dtype=torch.long)
        self.n_system = torch.zeros(batch, dtype=torch.long)
        self.n_fun = torch.zeros(batch, dtype=torch.long)
        self.start_counts = (self.n_system.clone(), self.n_fun.clone())  # at the start of the current iteration
        self.best_val = torch.full((batch,), math.inf, dtype=f64)
        self.best_loss = torch.empty(0)
        self.best_x = x.clone()
        self.start_best = (self.best_val.clone(), self.best_loss, self.best_x.clone())
        self.has_first = torch.zeros(batch, dtype=torch.bool)
        self.pred_first = torch.full((batch,), math.inf, dtype=f64)
        self.first_x = x.clone()
        self.has_rejected = torch.zeros(batch, dtype=torch.bool)
        self.rejected_x = x.clone()
        self.rejected_f = torch.empty(0)
        self.rejected_d = torch.zeros_like(self.g)
        self.fresh = torch.ones(batch, dtype=torch.bool)  # a new model, not checked yet
        # The current trial: its step and damping (solve side), point, prediction and step size.
        self.d = torch.zeros_like(self.g)
        self.damp = torch.zeros_like(self.g)
        self.x_new = x.clone()
        self.pred = torch.zeros(batch, dtype=f64)
        self.step_max = torch.zeros(batch, dtype=f64)
        self.trial_system = torch.zeros(batch, dtype=torch.bool)
        # An accepted value-only trial waiting for its system: what the acceptance saw.
        self.rho = torch.zeros(batch, dtype=f64)
        self.fn_tested = torch.zeros(batch, dtype=f64)
        # The replies of the current iteration (its trial, and the system at an accepted value-only trial), from which
        # a handed-off problem's generator is answered when it asks for them again.
        self.trial_loss = self.confirm_loss = torch.empty(0)
        self.trial_g, self.confirm_g = torch.zeros_like(self.g), torch.zeros_like(self.g)
        self.trial_H, self.confirm_H = torch.zeros_like(self.H), torch.zeros_like(self.H)
        self.cache: dict[int, list[tuple[str, torch.Tensor, Any]]] = {}


def lane(t: torch.Tensor) -> torch.Tensor:
    """``t`` on the CPU in float64, where the decisions are made: cast on the CPU (MPS has no float64)."""
    return transfer(t, "cpu", torch.float64)


def lm_phases(
    system: Callable,
    value_fun: Callable | None,
    x0: torch.Tensor,
    make_row: Callable[[int, LevenbergMarquardtResume], Requests[OptimizeResult]],
    *,
    args: tuple,
    rows_of: Callable[[tuple, list[int]], tuple],
    system_rows: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    value_rows: Callable[..., torch.Tensor],
    manifold: Any,
    max_batch: int | None,
    solve_device: str | torch.device,
    solve_dtype: torch.dtype,
    options: dict[str, Any],
) -> tuple[dict[str, Any], dict[int, OptimizeResult]]:
    """Run Levenberg-Marquardt without bounds on every problem of ``x0``, ``(B, *shape)``, in vectorised phases.

    ``system(x, *args)`` and ``value_fun`` are the batched functions; ``system_rows`` and ``value_rows`` check their
    outputs and return ``(loss, g, H)`` with ``loss`` on the CPU and ``g``, ``H`` on the solve side, or the losses.
    ``make_row(i, state)`` creates problem ``i``'s generator resumed from ``state`` (its hand-off); ``options`` are the
    keyword arguments of :func:`piazzi.gauss_newton`, within :data:`PHASE_OPTIONS`.

    Returns the columns of the :class:`~piazzi._batched.BatchedOptimizeResult` (the fields of
    :class:`piazzi.OptimizeResult`, stacked, on the CPU), and the result of each problem handed to its generator, whose
    row of the columns is not filled in.
    """
    settings = {**_DEFAULTS, **options}
    max_iter, max_step, step_tol = settings["max_iter"], settings["max_step"], settings["step_tol"]
    ftol, gtol, xtol, tau = settings["ftol"], settings["gtol"], settings["xtol"], settings["tau"]
    max_rejections, marquardt = settings["max_rejections"], settings["damping"] == "marquardt"
    batch, shape, device = x0.shape[0], x0.shape[1:], x0.device
    x = x0.detach().to("cpu").reshape(batch, -1).clone()
    if manifold is not None:  # as check_x0: onto the manifold
        x = torch.stack([manifold.project(row).reshape(-1) for row in x])
    n_tangent = x.shape[1] if manifold is None else manifold.tangent_size(x[0])
    s = _Lanes(x, n_tangent, solve_device, solve_dtype)
    eps_x = torch.finfo(x.dtype).eps
    ridge_cap = torch.finfo(solve_dtype).max / 8.0
    stage = torch.full((batch,), _START, dtype=torch.long)
    done = torch.zeros(batch, dtype=torch.bool)
    handed = torch.zeros(batch, dtype=torch.bool)
    converged = torch.zeros(batch, dtype=torch.bool)
    n_iter = torch.zeros(batch, dtype=torch.long)
    messages: list[str] = [""] * batch
    results: list[OptimizeResult | None] = [None] * batch
    pending: dict[int, Any] = {}  # the pending request of each handed-off problem
    rows: dict[int, Requests[OptimizeResult]] = {}
    loss_dtype: list[torch.dtype] = []

    def on_solve(idx: torch.Tensor) -> torch.Tensor:
        return idx.to(s.g.device)

    def finish(idx: torch.Tensor, ok: bool, message: str, iterations: torch.Tensor) -> None:
        if idx.numel() == 0:
            return
        done[idx], converged[idx], n_iter[idx] = True, ok, iterations
        for i in idx.tolist():
            messages[i] = message

    def entry_scales(points: torch.Tensor) -> torch.Tensor:
        scale = points.abs() if manifold is None else manifold.entry_scale(points)
        return torch.maximum(scale, eps_x**0.5 * scale.amax(-1, keepdim=True))

    def unmoved(points: torch.Tensor, others: torch.Tensor) -> torch.Tensor:
        return ((others - points).abs() <= RESOLUTION_ULPS * eps_x * entry_scales(points)).all(-1)

    def retract(points: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        d_x = transfer(d, points.device, points.dtype)
        return points + d_x if manifold is None else manifold.plus(points, d_x).reshape(points.shape)

    def short(idx: torch.Tensor) -> torch.Tensor:
        """``step_small`` of each trial's step from its point (the trial point is the retracted step)."""
        small = s.step_max[idx] < step_tol
        if xtol > 0:
            change = torch.linalg.vector_norm(s.x_new[idx] - s.x[idx], dim=-1)
            small = small | (change <= xtol * (xtol + torch.linalg.vector_norm(s.x[idx], dim=-1)))
        return small

    def record(idx: torch.Tensor, points: torch.Tensor, losses: torch.Tensor) -> None:
        """Note each evaluation's loss: the lowest finite one per problem and its point, the earliest on ties."""
        values = losses.to(torch.float64)
        better = torch.isfinite(values) & (values < s.best_val[idx])
        if bool(better.any()):
            where = idx[better]
            s.best_val[where], s.best_loss[where], s.best_x[where] = values[better], losses[better], points[better]

    def hand_off(idx: torch.Tensor, with_step: bool) -> None:
        """Hand each problem of ``idx`` to its generator, resumed at the start of its current iteration."""
        for i in idx.tolist():
            loop = Resume(
                s.x[i].clone(),
                s.f[i].clone(),
                None,
                LocalQuadraticModel(s.f[i].clone(), s.g[i].clone(), s.H[i].clone()),
                int(s.it[i]),
                int(s.rejections[i]),
                (s.rejected_x[i].clone(), s.rejected_f[i].clone(), s.rejected_d[i].clone())
                if bool(s.has_rejected[i])
                else None,
            )
            best_val, best_loss, best_x = s.start_best
            state = LevenbergMarquardtResume(
                loop,
                lam=float(s.lam[i]),
                nu=float(s.nu[i]),
                curvature_seen=s.seen[i].clone() if marquardt else None,
                pred_first=float(s.pred_first[i]) if bool(s.has_first[i]) else math.inf,
                first_x=s.first_x[i].clone() if bool(s.has_first[i]) else None,
                step=s.d[i].clone() if with_step else None,
                point=s.x_new[i].clone() if with_step else None,
                n_system=int(s.start_counts[0][i]),
                n_fun=int(s.start_counts[1][i]),
                recorded_best=(best_x[i].clone(), best_loss[i].clone()) if math.isfinite(best_val[i]) else None,
            )
            handed[i] = True
            if stage[i] in (_TRIAL, _CONFIRM):  # the evaluations of this iteration, which the generator asks for again
                point, si = s.x_new[i].clone(), int(on_solve(torch.tensor(i)))
                if bool(s.trial_system[i]):
                    trial_reply = (s.trial_loss[i].clone(), s.trial_g[si].clone(), s.trial_H[si].clone())
                    s.cache[i] = [(SYSTEM, point, trial_reply)]
                else:
                    s.cache[i] = [(VALUE, point, s.trial_loss[i].clone())]
                if stage[i] == _CONFIRM:
                    confirm_reply = (s.confirm_loss[i].clone(), s.confirm_g[si].clone(), s.confirm_H[si].clone())
                    s.cache[i].append((SYSTEM, point, confirm_reply))
            rows[i] = make_row(i, state)
            advance(i, None, first=True)

    def advance(i: int, reply: Any, first: bool = False) -> None:
        """Send ``reply`` to handed-off problem ``i`` (or start it), answering from its cached replies while it can."""
        gen = rows[i]
        cache = s.cache.get(i, [])
        while True:
            try:
                request = next(gen) if first else gen.send(reply)
            except StopIteration as stop:
                results[i] = stop.value
                pending.pop(i, None)
                s.cache.pop(i, None)
                return
            first = False
            hit = next(
                (k for k, (kind, px, _) in enumerate(cache) if kind == request.kind and torch.equal(px, request.x)),
                None,
            )
            if hit is None:
                pending[i] = request
                return
            reply = cache.pop(hit)[2]

    def start_step(idx: torch.Tensor) -> None:
        """Check new models, then solve the damped step of each problem in ``idx`` and make its trial point."""
        fresh = idx[s.fresh[idx]]
        if fresh.numel():
            g, H = s.g[on_solve(fresh)], s.H[on_solve(fresh)]
            finite = (torch.isfinite(g).all(-1) & torch.isfinite(H).flatten(1).all(-1)).cpu()
            finish(fresh[~finite], False, "gradient or curvature is not finite", s.it[fresh[~finite]])
            g_max = lane(g.abs().amax(-1))
            finish(fresh[finite & (g_max == 0)], True, "gradient is zero", s.it[fresh[finite & (g_max == 0)]])
            if gtol > 0:
                small = finite & (g_max != 0) & (g_max <= gtol)
                finish(fresh[small], True, "gradient below gtol", s.it[fresh[small]])
            s.fresh[fresh] = False
        idx = idx[~done[idx]]
        out_of_iterations = idx[s.it[idx] >= max_iter]
        finish(out_of_iterations, False, "max_iter reached", torch.full_like(out_of_iterations, max_iter))
        idx = idx[~done[idx]]
        if idx.numel() == 0:
            return
        s.start_counts[0][idx], s.start_counts[1][idx] = s.n_system[idx], s.n_fun[idx]
        s.start_best[0][idx], s.start_best[1][idx], s.start_best[2][idx] = (
            s.best_val[idx],
            s.best_loss[idx],
            s.best_x[idx],
        )
        si = on_solve(idx)
        g, H = s.g[si], s.H[si]
        diag = H.diagonal(dim1=-2, dim2=-1)
        lam = transfer(s.lam[idx], g.device, g.dtype)[:, None]
        if marquardt:
            seen = torch.maximum(s.seen[si], diag)  # MINPACK: the largest curvature seen so far
            s.seen[si] = seen
            scale = seen.amax(-1, keepdim=True)
            damp = lam * torch.maximum(seen, 1e-12 * scale)
        else:
            damp = lam.expand_as(g)
        d, info = torch.linalg.solve_ex(H + torch.diag_embed(damp), -g)
        d_max = d.abs().amax(-1)
        d = d * torch.clamp(max_step / torch.clamp(d_max, min=1e-12), max=1.0)[:, None]
        solved = ((info == 0) & torch.isfinite(d_max)).cpu()
        pred = -((g * d).sum(-1) + 0.5 * (d * (H @ d[..., None])[..., 0]).sum(-1))
        s.d[si], s.damp[si] = d, damp
        s.pred[idx] = lane(pred)
        s.step_max[idx] = lane(d.abs().amax(-1))
        x_new = retract(s.x[idx], d.to("cpu"))
        s.x_new[idx] = x_new
        moved = (x_new != s.x[idx]).any(-1)
        repeated = moved & s.has_rejected[idx] & (x_new == s.rejected_x[idx]).all(-1)
        hand_off(idx[~solved], with_step=False)
        hand_off(idx[solved & (~moved | repeated)], with_step=True)
        idx = idx[solved & moved & ~repeated]
        s.trial_system[idx] = (s.rejections[idx] == 0) | (value_fun is None)
        stage[idx] = _TRIAL

    def accept(idx: torch.Tensor, fn: torch.Tensor, f_next: torch.Tensor, f_new: torch.Tensor, g_new, H_new) -> None:
        """Move each problem of ``idx`` to its accepted trial; ``fn`` is the loss that the acceptance saw."""
        si = on_solve(idx)
        lightly = (s.damp[si] <= 1e-3 * s.H[si].diagonal(dim1=-2, dim2=-1).abs()).all(-1).cpu()
        is_short = short(idx)
        gn_check = is_short & ~lightly  # the Gauss-Newton step must judge the distance: the generator's rule
        hand_off(idx[gn_check], with_step=True)
        keep_rows = ~gn_check
        idx, fn, f_next, f_new = idx[keep_rows], fn[keep_rows], f_next[keep_rows], f_new[keep_rows]
        g_new, H_new = g_new[keep_rows.to(g_new.device)], H_new[keep_rows.to(H_new.device)]
        is_short = is_short[keep_rows]
        if idx.numel() == 0:
            return
        si = on_solve(idx)
        descent = ((s.g[si] * s.d[si]).sum(-1) < 0).cpu()
        stops = is_short & descent
        s.lam[idx] = damping_after_accept(s.lam[idx], s.rho[idx], 0.0)  # no damping floor: no failed solve here
        s.nu[idx] = 2.0
        ftol_hit = function_change_small(ftol, s.f_val[idx], fn)
        s.x[idx], s.f[idx], s.f_val[idx] = s.x_new[idx], f_new, f_next
        s.g[si], s.H[si] = g_new, H_new
        s.rejections[idx], s.has_rejected[idx], s.has_first[idx], s.fresh[idx] = 0, False, False, True
        s.it[idx] += 1
        finish(idx[stops], True, "step below step_tol", s.it[idx[stops]])
        finish(idx[~stops & ftol_hit], True, "function change below ftol", s.it[idx[~stops & ftol_hit]])
        stage[idx] = _STEP

    def judge(idx: torch.Tensor, f_new: torch.Tensor, g_new, H_new) -> None:
        """The acceptance test of each problem's trial, at loss ``f_new`` (with its model for a system trial)."""
        fn = f_new.to(torch.float64)
        f_val, pred = s.f_val[idx], s.pred[idx]
        noise = rounding_noise(f_val, loss_dtype[0])
        rho = gain_ratio(f_val - fn, pred)
        small = trial_small(s.step_max[idx], fn, f_val, noise, step_tol)
        ok = accept_trial(torch.ones_like(small), fn, f_val, pred, rho, small, 0.0)
        s.rho[idx], s.fn_tested[idx] = rho, fn
        system_trial = s.trial_system[idx]
        if g_new is not None:
            take = ok & system_trial
            accept(idx[take], fn[take], fn[take], f_new[take], g_new[on_solve(take)], H_new[on_solve(take)])
        confirm = ok & ~system_trial  # an accepted value-only trial: its system next
        stage[idx[confirm]] = _CONFIRM
        reject(idx[~ok], fn[~ok], f_new[~ok])

    def reject(idx: torch.Tensor, fn: torch.Tensor, f_new: torch.Tensor) -> None:
        """Raise the damping of each problem of ``idx``, whose trial at loss ``fn`` was rejected."""
        if idx.numel() == 0:
            return
        first = s.rejections[idx] == 0
        pred_first = torch.where(first, s.pred[idx], s.pred_first[idx])
        first_x = torch.where(first[:, None], s.x_new[idx], s.first_x[idx])
        has_first = first | s.has_first[idx]
        f_val, finite = s.f_val[idx], torch.isfinite(fn)
        noise = rounding_noise(f_val, loss_dtype[0])
        # The evidence at a minimiser, which the generator weighs with solves of its own.
        evidence = has_first & finite & unmoved(s.x[idx], first_x)
        evidence |= below_noise(pred_first, fn, f_val, loss_dtype[0])
        evidence |= finite & (s.pred[idx].abs() <= noise) & (fn <= f_val + noise)  # the Gauss-Newton trial
        hand_off(idx[evidence], with_step=True)
        stay = ~evidence
        idx, f_new = idx[stay], f_new[stay]
        if idx.numel() == 0:
            return
        s.has_first[idx], s.pred_first[idx], s.first_x[idx] = has_first[stay], pred_first[stay], first_x[stay]
        si = on_solve(idx)
        if marquardt:
            d_max = torch.maximum(s.H[si].diagonal(dim1=-2, dim2=-1).amax(-1), s.seen[si].amax(-1))
            d_max = torch.clamp(lane(d_max), min=1e-300)
        else:
            d_max = torch.ones_like(s.lam[idx])
        lam = s.lam[idx]
        s.lam[idx] = damping_after_reject(lam, lam * s.nu[idx], ridge_cap / d_max)
        s.nu[idx] *= 2.0
        s.rejected_x[idx], s.rejected_f[idx], s.rejected_d[si] = s.x_new[idx], f_new, s.d[si]
        s.has_rejected[idx] = True
        s.rejections[idx] += 1
        s.it[idx] += 1
        out = idx[s.rejections[idx] >= max_rejections]
        finish(out, False, "too many rejected steps in a row", s.it[out])
        stage[idx] = _STEP

    def evaluate(kind: str, phase_idx: torch.Tensor, points: torch.Tensor) -> None:
        """One call of ``kind`` per ``max_batch`` chunk, on the phase problems ``phase_idx`` and handed-off ones."""
        gen_rows = [i for i, request in pending.items() if request.kind == kind]
        members = phase_idx.tolist() + gen_rows
        if not members:
            return
        all_points = points if not gen_rows else torch.cat([points, torch.stack([pending[i].x for i in gen_rows])])
        step = len(members) if max_batch is None else max_batch
        for start in range(0, len(members), step):
            chunk = members[start : start + step]
            k = len(chunk)
            x_call = all_points[start : start + k].reshape(k, *shape).to(device)
            n_phase = max(0, min(k, len(phase_idx) - start))
            with torch.no_grad():
                if kind == SYSTEM:
                    loss, g, H = system_rows(system(x_call.clone(), *rows_of(args, chunk)), k)
                    replies = [(loss[j], g[j], H[j]) for j in range(n_phase, k)]
                else:
                    assert value_fun is not None  # a value request is only made with a value_fun
                    loss = value_rows(value_fun(x_call.clone(), *rows_of(args, chunk)), k)
                    g = H = None
                    replies = list(loss[n_phase:].unbind())
            if n_phase:
                idx = phase_idx[start : start + n_phase]
                if g is None or H is None:
                    deliver_value(idx, loss[:n_phase])
                else:
                    deliver_system(idx, loss[:n_phase], g[:n_phase], H[:n_phase])
            for i, reply in zip(chunk[n_phase:], replies, strict=True):
                pending.pop(i)
                advance(i, reply)

    def note(idx: torch.Tensor, loss: torch.Tensor) -> None:
        """Set up the loss dtype at the first reply, and record each problem's evaluation."""
        if not loss_dtype:
            loss_dtype.append(loss.dtype)
            s.f = torch.zeros(batch, dtype=loss.dtype)
            s.best_loss = torch.full((batch,), math.nan, dtype=loss.dtype)
            s.rejected_f, s.trial_loss, s.confirm_loss = (s.best_loss.clone() for _ in range(3))
            s.start_best = (s.start_best[0], s.best_loss.clone(), s.start_best[2])
        record(idx, s.x_new[idx] if bool((stage[idx] != _START).all()) else s.x[idx], loss)

    def deliver_system(idx: torch.Tensor, loss: torch.Tensor, g: torch.Tensor, H: torch.Tensor) -> None:
        """The replies of a call of the system to the phase problems ``idx``: counted, recorded, then acted on."""
        note(idx, loss)
        s.n_system[idx] += 1
        starting, trial, confirming = (stage[idx] == v for v in (_START, _TRIAL, _CONFIRM))
        if bool(starting.any()):
            begin(idx[starting], loss[starting], g[on_solve(starting)], H[on_solve(starting)])
        if bool(trial.any()):
            ti, ts = idx[trial], on_solve(trial)
            s.trial_loss[ti], s.trial_g[on_solve(ti)], s.trial_H[on_solve(ti)] = loss[trial], g[ts], H[ts]
            judge(ti, loss[trial], g[ts], H[ts])
        if bool(confirming.any()):
            ci, cs = idx[confirming], on_solve(confirming)
            s.confirm_loss[ci], s.confirm_g[on_solve(ci)], s.confirm_H[on_solve(ci)] = loss[confirming], g[cs], H[cs]
            lc = loss[confirming]
            accept(ci, s.fn_tested[ci], lc.to(torch.float64), lc, g[cs], H[cs])

    def deliver_value(idx: torch.Tensor, loss: torch.Tensor) -> None:
        """The losses of a call of ``value_fun`` to the phase problems ``idx`` (their trials)."""
        note(idx, loss)
        s.n_fun[idx] += 1
        s.trial_loss[idx] = loss
        judge(idx, loss, None, None)

    def begin(idx: torch.Tensor, loss: torch.Tensor, g: torch.Tensor, H: torch.Tensor) -> None:
        si = on_solve(idx)
        s.f[idx], s.f_val[idx] = loss, loss.to(torch.float64)
        s.g[si], s.H[si] = g, H
        not_finite = ~torch.isfinite(s.f_val[idx])
        finish(idx[not_finite], False, "objective is not finite at x0", torch.zeros_like(idx[not_finite]))
        if n_tangent == 0:
            finish(idx[~not_finite], True, "no free parameters", torch.zeros_like(idx[~not_finite]))
        if n_tangent and not marquardt:  # what lam multiplies: max(diag H) for identity damping, 1 for Marquardt's
            s.lam[idx] = tau * lane(H.diagonal(dim1=-2, dim2=-1).amax(-1))
        else:
            s.lam[idx] = tau
        stage[idx] = _STEP

    all_rows = torch.arange(batch)
    evaluate(SYSTEM, all_rows, s.x)
    while True:
        live = ~done & ~handed
        start_step(all_rows[live & (stage == _STEP)])
        live = ~done & ~handed
        trial = live & (stage == _TRIAL)
        system_idx = all_rows[(trial & s.trial_system) | (live & (stage == _CONFIRM))]
        value_idx = all_rows[trial & ~s.trial_system]
        if system_idx.numel() == 0 and value_idx.numel() == 0 and not pending:
            break
        evaluate(SYSTEM, system_idx, s.x_new[system_idx])
        if value_fun is not None:
            evaluate(VALUE, value_idx, s.x_new[value_idx])
    # The columns of the result, row by row as the generators give them; a handed-off problem's row is its result's.
    none = ~torch.isfinite(s.best_val)
    columns: dict[str, Any] = {
        "x": s.x.reshape(batch, *shape).clone(),
        "fun": s.f.clone(),
        "aux": [None] * batch,
        "n_iter": n_iter,
        "n_fun_grad": torch.zeros(batch, dtype=torch.long),
        "n_fun": s.n_fun,
        "n_system": s.n_system,
        "converged": converged,
        "message": messages,
        "n_linear_iter": torch.zeros(batch, dtype=torch.long),
        "recorded_best_x": s.best_x.masked_fill(none[:, None], math.nan).reshape(batch, *shape),
        "recorded_best_fun": s.best_loss.masked_fill(none, math.nan),
    }
    handed_results = {i: r for i, r in enumerate(results) if r is not None}
    assert set(handed_results) == set(all_rows[handed].tolist())
    return columns, handed_results
