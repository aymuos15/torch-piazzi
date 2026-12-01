"""A fixed tangent chart for backends that optimise a flat vector."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import torch

from ._common import Callback, IterationInfo, OptimizeResult, check_x0
from ._manifolds import Manifold, XScale, scaled_manifold


class FixedAnchor:
    """Map a backend's flat variables to points about one fixed anchor."""

    def __init__(self, x0: torch.Tensor, manifold: Manifold | None, x_scale: XScale | None):
        chart = scaled_manifold(manifold, x_scale)
        assert chart is not None  # callers construct a chart only for manifold or scaled runs
        self.anchor, self.shape = check_x0(x0)
        self.manifold = chart
        self.x0 = self.anchor.new_zeros(chart.tangent_size(self.anchor))
        if self.x0.numel() == 0:
            raise ValueError("a fixed-anchor backend requires at least one free parameter")

    def point(self, delta: torch.Tensor) -> torch.Tensor:
        """Retract a tangent point and give the recipient its own ambient tensor."""
        return self.manifold.plus(self.anchor, delta.reshape(-1)).reshape(self.shape).clone()

    def wrap_fun(self, fun: Callable) -> Callable:
        """Pass an ambient point to the user's objective and preserve its arguments."""

        def wrapped(delta, *args, **kwargs):
            return fun(self.point(delta), *args, **kwargs)

        return wrapped

    def wrap_callback(self, callback: Callback | None) -> Callback | None:
        """Report ambient points while leaving the backend's iteration state intact."""
        if callback is None:
            return None

        def wrapped(info: IterationInfo) -> bool | None:
            with torch.no_grad():
                point = self.point(info.x)
            return callback(replace(info, x=point))

        return wrapped

    def result(self, result: OptimizeResult) -> OptimizeResult:
        """Map the checked solution to the ambient space without evaluating the objective."""
        with torch.no_grad():
            return replace(result, x=self.point(result.x))
