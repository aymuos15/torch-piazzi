"""Levenberg-Marquardt's scaling and far starts, regression tests for #54.

- NIST MGH17 (Osborne 1; public domain, https://www.itl.nist.gov/div898/strd/nls/data/mgh17.shtml), model
  ``y = b1 + b2 exp(-b4 x) + b3 exp(-b5 x)``, from NIST's start 1. With a damping scaled by the current ``diag(H)``
  and at most 6 rejected steps in a row, ``lm`` stopped at the first iteration; with more rejections it fell into
  a local minimum of cost 0.553.
- The damping of ``damping="marquardt"`` follows the largest ``diag(H)`` seen, as in MINPACK, but the check steps
  that judge convergence use the current one.
- NIST MGH10 (Meyer; https://www.itl.nist.gov/div898/strd/nls/data/mgh10.shtml), model ``y = b1 exp(b2 / (x + b3))``,
  from NIST's start 1: solved with a tiny initial damping ``tau``.
"""

import pytest
import torch

import piazzi

X = torch.tensor(
    [
        0,
        10,
        20,
        30,
        40,
        50,
        60,
        70,
        80,
        90,
        100,
        110,
        120,
        130,
        140,
        150,
        160,
        170,
        180,
        190,
        200,
        210,
        220,
        230,
        240,
        250,
        260,
        270,
        280,
        290,
        300,
        310,
        320,
    ],
    dtype=torch.float64,
)
Y = torch.tensor(
    [
        0.844,
        0.908,
        0.932,
        0.936,
        0.925,
        0.908,
        0.881,
        0.85,
        0.818,
        0.784,
        0.751,
        0.718,
        0.685,
        0.658,
        0.628,
        0.603,
        0.58,
        0.558,
        0.538,
        0.522,
        0.506,
        0.49,
        0.478,
        0.467,
        0.457,
        0.448,
        0.438,
        0.431,
        0.424,
        0.42,
        0.414,
        0.411,
        0.406,
    ],
    dtype=torch.float64,
)
CERTIFIED = torch.tensor(
    [3.7541005211e-01, 1.9358469127e00, -1.4646871366e00, 1.2867534640e-02, 2.2122699662e-02], dtype=torch.float64
)
START_1 = torch.tensor([50.0, 150.0, -100.0, 1.0, 2.0], dtype=torch.float64)


def residuals(b):
    return b[0] + b[1] * torch.exp(-X * b[3]) + b[2] * torch.exp(-X * b[4]) - Y


def correct_digits(b):
    return -torch.log10(((b - CERTIFIED).abs() / CERTIFIED.abs()).max()).item()


def test_lm_marquardt_solves_mgh17_from_the_far_start():
    res = piazzi.least_squares(
        residuals,
        START_1,
        method="lm",
        damping="marquardt",
        max_step=float("inf"),
        max_iter=2000,
        step_tol=1e-8,
        ftol=1e-14,
    )
    assert res.fun.item() == pytest.approx(0.5 * 5.4648946975e-05, rel=1e-6), res.message
    assert correct_digits(res.x) > 5


def test_lm_marquardt_scales_by_the_largest_curvature_seen():
    """The damping handed to a custom linear solver does not shrink with the curvature of a coordinate."""
    seen = []

    def solver(model, damping):
        seen.append((model.H.diagonal().clone(), damping.clone()))
        return torch.linalg.solve(model.H + torch.diag(damping), -model.g)

    def residual(x):
        # The curvature of the second coordinate collapses as it grows: exp(-x[1]) saturates.
        return torch.stack([x[0] - 1.0, torch.exp(-x[1]) * 10.0 - 1.0])

    piazzi.least_squares(
        residual,
        torch.tensor([0.0, 0.0], dtype=torch.float64),
        method="lm",
        damping="marquardt",
        linear_solver=solver,
        max_iter=30,
    )
    curvature = torch.stack([d for d, _ in seen])
    damping = torch.stack([m for _, m in seen])
    assert curvature[:, 1].min() < 0.1 * curvature[:, 1].max()  # the curvature does collapse in this run
    # damping = lam * (the largest diag(H) seen so far): the ratio between coordinates follows the running maxima.
    largest = torch.cummax(curvature, dim=0).values
    assert torch.allclose(damping[:, 1] / damping[:, 0], largest[:, 1] / largest[:, 0], rtol=1e-9)


def test_lm_judges_the_distance_to_the_minimiser_with_the_current_curvature():
    """The lightly ridged Gauss-Newton check steps are scaled by the current ``diag(H)``, not by the largest seen.

    A ridge scaled by a curvature that has since collapsed would be heavy, the checked step short, and a short
    damped step would then be taken for convergence.
    """
    calls = []

    def solver(model, damping):
        calls.append((model.H.diagonal().clone(), damping.clone()))
        return torch.linalg.solve(model.H + torch.diag(damping), -model.g)

    def residual(x):
        return torch.stack([x[0] - 1.0, 1000.0 * torch.exp(-x[1]) - 1.0])

    piazzi.least_squares(
        residual,
        torch.tensor([0.0, 0.0], dtype=torch.float64),
        method="lm",
        damping="marquardt",
        linear_solver=solver,
        max_iter=200,
        step_tol=0.5,  # steps become short while the curvature of x[1] has partly collapsed: check steps are taken
    )
    curvature = torch.stack([d for d, _ in calls])
    damping = torch.stack([m for _, m in calls])
    ratio = damping / curvature
    checks = (ratio[:, 0] - 1e-6).abs() < 1e-12  # the first coordinate's curvature is constant: its ratio is the ridge
    assert checks.any()  # the run does take check steps
    assert torch.allclose(ratio[checks, 1], torch.full_like(ratio[checks, 1], 1e-6), rtol=1e-9)


# NIST StRD MGH10 (public domain, https://www.itl.nist.gov/div898/strd/nls/data/mgh10.shtml): y = b1 exp(b2 / (x + b3)).
X10 = torch.tensor([50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 125], dtype=torch.float64)
Y10 = torch.tensor(
    [34780, 28610, 23650, 19630, 16370, 13720, 11540, 9744, 8261, 7030, 6005, 5147, 4427, 3820, 3307, 2872],
    dtype=torch.float64,
)
CERTIFIED_10 = torch.tensor([5.6096364710e-03, 6.1813463463e03, 3.4522363462e02], dtype=torch.float64)
START_1_MGH10 = torch.tensor([2.0, 4.0e5, 2.5e4], dtype=torch.float64)


def residuals_10(b):
    return b[0] * torch.exp(b[1] / (X10 + b[2])) - Y10


def test_lm_with_a_tiny_initial_damping_solves_mgh10_from_the_far_start():
    """A tiny ``tau`` starts from an almost undamped trial and raises the damping until a trial is accepted.

    The default ``tau`` accepts a short first step and runs into a valley where b1 -> 0, creeping until the iteration
    limit; the first accepted step of the undamped start is longer and leads to the minimum.
    """
    res = piazzi.least_squares(
        residuals_10,
        START_1_MGH10,
        method="lm",
        damping="marquardt",
        tau=1e-14,
        max_step=float("inf"),
        max_iter=2000,
        step_tol=1e-8,
        ftol=1e-14,
    )
    assert res.fun.item() == pytest.approx(0.5 * 87.945855171, rel=1e-6), res.message
    digits = -torch.log10(((res.x - CERTIFIED_10).abs() / CERTIFIED_10.abs()).max()).item()
    assert digits > 5
