"""Record and compare the exact paths of the solvers, bit for bit: a check that a refactoring changes nothing.

Usage:
    uv run python scripts/trace_runs.py record OUT.pkl      # with the code to check (a branch)
    uv run python scripts/trace_runs.py compare A.pkl B.pkl  # A from main, B from the branch

Record on main (in a worktree of main, or before the change) and on the branch, then compare. The benchmarks check
outcomes and counts; this checks paths: for every run, every residual evaluation (its point and residuals, or a marker
for an evaluation under forward-mode autodiff), every callback snapshot (iteration, point, loss, acceptance, counts) and
the result (point, loss, counts, convergence, message, recorded best point), bit for bit.

The runs (2,371, about two minutes): ``lm`` (identity and Marquardt damping, ``tau=1e-14``), ``gn`` (Armijo and
GLL), ``dogleg`` (traditional and subspace), ``trf`` (exact and subspace, Marquardt damping, ``first_trial="system"``)
``lm`` and ``trf`` in float32, robust losses (both curvatures), an auxiliary output and ``jacobian_mode="products"``
on the 35 MGH problems from their three starts; ``lm``, ``gn``, ``dogleg`` and ``trf``
on the ten problems with Gay's bounds; and every least-squares and generic solver on rigid registrations on SE(3)
(both sides and retractions, a pivot), SO(3) and a product manifold, in float32 and float64, with ``x_scale`` too.
``docs/contributing.md`` says when to run it.
"""

from __future__ import annotations

import pickle
import sys
import warnings

import torch

import piazzi
from piazzi.benchmark import get_problem

LEAST_SQUARES = {
    "lm": {"method": "lm"},
    "lm-marquardt": {"method": "lm", "damping": "marquardt"},
    "lm-tau": {"method": "lm", "tau": 1e-14},
    "gn": {"method": "gn"},
    "gn-gll": {"method": "gn", "line_search": "gll"},
    "dogleg": {"method": "dogleg"},
    "dogleg-subspace": {"method": "dogleg", "dogleg_type": "subspace"},
    "trf": {"method": "trf"},
    "trf-subspace": {"method": "trf", "tr_solver": "subspace"},
    "trf-marquardt": {"method": "trf", "damping": "marquardt"},
    "trf-system": {"method": "trf", "first_trial": "system"},
}
# Robust losses (both curvatures), an auxiliary output (tensors and other leaves) and residual_model's products mode.
ROBUST = {
    "lm-soft_l1": {"method": "lm", "loss": "soft_l1", "f_scale": 0.1},
    "lm-cauchy-scipy": {"method": "lm", "loss": "cauchy", "f_scale": 0.1, "curvature": "scipy"},
    "trf-arctan": {"method": "trf", "loss": "arctan", "f_scale": 0.5},
    "dogleg-huber": {"method": "dogleg", "loss": "huber", "f_scale": 0.5},
}
FLOAT32 = ("lm", "trf")
BOUNDED = ("lm", "gn", "dogleg", "trf")
BOUNDED_PROBLEMS = (3, 4, 5, 7, 9, 11, 12, 14, 16, 18)


def _residual_trace(fun, log):
    """``fun``, recording each evaluation: its point and residuals, or a marker under forward-mode autodiff."""

    def traced(x):
        r = fun(x)
        values = r[0] if isinstance(r, tuple) else r  # (r, aux) with has_aux
        try:
            log.append(("r", x.tolist(), values.detach().tolist()))
        except Exception:  # a functorch wrapper, under jacfwd, has no values to read
            log.append(("J",))
        return r

    return traced


def _snapshot(log):
    def callback(info):
        log.append(
            (
                "it",
                info.iteration,
                info.x.clone(),
                info.fun.clone(),
                info.accepted,
                info.n_system,
                info.n_fun,
                info.n_fun_grad,
            )
        )

    return callback


def _outcome(res):
    return (
        res.x,
        res.fun,
        res.n_iter,
        res.n_system,
        res.n_fun,
        res.n_fun_grad,
        res.converged,
        res.message,
        res.recorded_best_x,
        res.recorded_best_fun,
    )


def _least_squares(fun, x0, options, **extra):
    log = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            res = piazzi.least_squares(_residual_trace(fun, log), x0, callback=_snapshot(log), **options, **extra)
        except Exception as err:  # an error is part of the path
            return log, repr(err)
    return log, _outcome(res)


def _minimize(fun, x0, method, manifold):
    log = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            res = piazzi.minimize(
                fun, x0, method, manifold=manifold, callback=_snapshot(log), options={"max_iter": 300}
            )
        except Exception as err:
            return log, repr(err)
    return log, _outcome(res)


def _registrations(dtype):
    """Rigid registrations on SE(3) (two settings), SO(3) and a product of SE(3) and a Subset, from four seeds."""
    for seed in range(4):
        g = torch.Generator().manual_seed(seed)
        P = (5 * torch.randn(30, 3, generator=g, dtype=torch.float64) + torch.tensor([10.0, 8.0, -6.0])).to(dtype)
        T = piazzi.se3_exp(torch.randn(6, generator=g, dtype=torch.float64)).to(dtype)
        Q = P @ T[:3, :3].T + T[:3, 3] + 0.01 * torch.randn(30, 3, generator=g, dtype=torch.float64).to(dtype)
        eye4 = torch.eye(4, dtype=dtype)
        for name, M in (("se3", piazzi.SE3()), ("se3-left-exp-pivot", piazzi.SE3("left", "exp", P.mean(0)))):
            yield f"{name}-{seed}", M, (lambda X, P=P, Q=Q: P @ X[:3, :3].T + X[:3, 3] - Q), eye4
        yield (
            f"so3-{seed}",
            piazzi.SO3(),
            (lambda R, P=P, Q=Q, T=T: P @ R.T - (Q - T[:3, 3])),
            torch.eye(3, dtype=dtype),
        )
        prod = piazzi.Product(piazzi.SE3(), piazzi.Subset(2, constant=[1]))

        def fun(x, P=P, Q=Q, prod=prod):
            X, s = prod.split(x)
            return s[0] * (P @ X[:3, :3].T) + X[:3, 3] + s[1] - Q

        yield f"product-{seed}", prod, fun, prod.join(eye4, torch.tensor([1.0, 0.0], dtype=dtype))


def record() -> dict:
    out = {}
    for k in range(1, 36):
        pb = get_problem(f"mgh.pb{k}", dtype=torch.float64)
        pb32 = get_problem(f"mgh.pb{k}", dtype=torch.float32)
        for s in range(3):
            for name, options in LEAST_SQUARES.items():
                out[("mgh", k, s, name)] = _least_squares(pb.fun, pb.starts[s].clone(), {**options, "max_iter": 200})
            for name, options in ROBUST.items():
                out[("robust", k, s, name)] = _least_squares(pb.fun, pb.starts[s].clone(), {**options, "max_iter": 200})

            def with_aux(x, fun=pb.fun):
                r = fun(x)
                return r, {"max": r.abs().max(), "label": "residuals", "pair": (r[:1], 3)}

            out[("aux", k, s, "lm")] = _least_squares(
                with_aux, pb.starts[s].clone(), {"method": "lm", "max_iter": 200}, has_aux=True
            )
            out[("products", k, s, "lm")] = _least_squares(
                pb.fun, pb.starts[s].clone(), {"method": "lm", "max_iter": 200}, jacobian_mode="products"
            )
            for name in FLOAT32:
                out[("mgh32", k, s, name)] = _least_squares(
                    pb32.fun, pb32.starts[s].clone(), {**LEAST_SQUARES[name], "max_iter": 200}
                )
    for k in BOUNDED_PROBLEMS:
        pb = get_problem(f"mgh.pb{k}", dtype=torch.float64, bounded=True)
        assert pb.bounds is not None
        for s in range(3):
            x0 = torch.minimum(torch.maximum(pb.starts[s].clone(), pb.bounds[0]), pb.bounds[1])
            for name in BOUNDED:
                out[("bounded", k, s, name)] = _least_squares(
                    pb.fun, x0, {**LEAST_SQUARES[name], "max_iter": 200}, bounds=pb.bounds
                )
    for dtype in (torch.float64, torch.float32):
        for name, M, fun, x0 in _registrations(dtype):
            for method in ("lm", "gn", "dogleg", "trf"):
                out[("manifold", str(dtype), name, method)] = _least_squares(
                    fun, x0, {"method": method, "max_iter": 100}, manifold=M
                )
            out[("manifold", str(dtype), name, "lm-x_scale")] = _least_squares(
                fun, x0, {"method": "lm", "max_iter": 50}, manifold=M, x_scale=0.5
            )
            for method in ("lbfgs", "bfgs", "hzcg"):
                out[("manifold", str(dtype), name, method)] = _minimize(
                    lambda x, fun=fun: 0.5 * fun(x).square().sum(), x0, method, M
                )
    return out


def _same(a, b) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, torch.Tensor):
        return (
            a.dtype == b.dtype
            and a.shape == b.shape
            and (torch.equal(a, b) or bool(a.isnan().all() and b.isnan().all()))
        )
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    return a == b or (a != a and b != b)


def main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[0] == "record":
        with open(argv[1], "wb") as f:
            pickle.dump(record(), f)
        return 0
    if len(argv) == 3 and argv[0] == "compare":
        with open(argv[1], "rb") as f:
            a = pickle.load(f)
        with open(argv[2], "rb") as f:
            b = pickle.load(f)
        differ = [k for k in a if k not in b or not _same(a[k], b[k])]
        missing = [k for k in b if k not in a]
        print(f"{len(a)} runs, {len(differ)} differ, {len(missing)} only in the second")
        for k in differ[:20]:
            print("  differs:", k)
        return 1 if differ or missing else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
