"""Compare torch.optim's fixed chart with manifold_recentering=True on SE(3) registrations.

Usage: uv run python scripts/manifold_recentering.py [--starts 20]

The source of the numbers quoted in docs/guide/manifolds.md ("Third-party backends"). For each initial
rotation (30 to 179 degrees from the truth) and each dtype, it registers a point set far from the origin
(rotations about its centroid, x_scale making a radian comparable to a unit of translation) from ``--starts``
random starts with ``torch.optim.LBFGS`` (strong Wolfe), once in the chart fixed at x0 and once re-centred at
every iteration, and prints a Markdown table of the runs that reached the truth and their median number of
value-and-gradient evaluations. A minute or two on a laptop CPU.
"""

from __future__ import annotations

import argparse
import math

import torch

import piazzi

ANGLES = (30, 90, 150, 175, 179)  # degrees between the start and the true pose
TOLERANCE = {torch.float64: 1e-8, torch.float32: 1e-4}  # max-norm error of the 4 x 4 pose that counts as solved


def problem(seed: int, angle_deg: float, dtype: torch.dtype):
    """A cost of a 4 x 4 pose, the true pose, and the manifold and scale to fit it with."""
    gen = torch.Generator().manual_seed(seed)
    points = torch.randn(50, 3, dtype=dtype, generator=gen) * 0.5 + torch.tensor([20.0, 0.0, 0.0], dtype=dtype)
    axis = torch.randn(3, dtype=dtype, generator=gen)
    omega = axis / axis.norm() * math.radians(angle_deg)
    truth = piazzi.se3_exp(torch.cat([torch.randn(3, dtype=dtype, generator=gen), omega]))
    moved = points @ truth[:3, :3].T + truth[:3, 3]

    def cost(T):
        return 0.5 * (points @ T[:3, :3].T + T[:3, 3] - moved).square().sum()

    manifold = piazzi.SE3(pivot=points.mean(0))
    scale = torch.tensor([1.0] * 3 + [0.05] * 3, dtype=dtype)  # a radian moves the points about 20 units
    return cost, truth, manifold, scale


def run(starts: int) -> list[str]:
    rows = []
    for dtype in (torch.float64, torch.float32):
        for angle in ANGLES:
            for recentre in (False, True):
                solved = []
                for seed in range(starts):
                    cost, truth, manifold, scale = problem(seed, angle, dtype)
                    options = {
                        "line_search_fn": "strong_wolfe",
                        "max_iter": 500,
                        "tolerance_change": 0.0,
                        "tolerance_grad": 1e-12 if dtype == torch.float64 else 1e-6,
                        "manifold_recentering": recentre,
                    }
                    res = piazzi.minimize(
                        cost,
                        torch.eye(4, dtype=dtype),
                        torch.optim.LBFGS,
                        manifold=manifold,
                        x_scale=scale,
                        options=options,
                    )
                    if (res.x - truth).abs().max().item() < TOLERANCE[dtype]:
                        solved.append(res.n_fun_grad)
                median = sorted(solved)[len(solved) // 2] if solved else "-"
                chart = "re-centred" if recentre else "fixed"
                rows.append(
                    f"| {str(dtype).removeprefix('torch.')} | {angle} | {chart} | {len(solved)}/{starts} | {median} |"
                )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--starts", type=int, default=20, help="random starts per angle (default: 20)")
    args = parser.parse_args()
    print("| dtype | rotation from the start (degrees) | chart | solved | median value-and-gradient evaluations |")
    print("|---|---:|---|---:|---:|")
    print("\n".join(run(args.starts)))


if __name__ == "__main__":
    main()
