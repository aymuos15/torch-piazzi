"""Vectorised phases of batched runs: the driver, which no solver owns.

A batched run (:mod:`piazzi._batched`) drives one generator of requests per problem, whose Python rules cost a fixed
amount per problem and iteration, whatever the evaluation costs. A *phase program* instead advances the problems that
are at the same stage of a solver together, in tensor operations with one entry per problem, with the rules of a single
run (:class:`piazzi._levenberg_marquardt.LevenbergMarquardtPhases` for Levenberg-Marquardt). What a program does not
implement it hands to the problem's generator, resumed where the problem was: the generator answers for that problem
from there to its end.

:class:`PhaseDriver` runs a program: it evaluates, each round, what the program's problems and the handed-off
generators ask for, in one call of the batched function per kind (split into calls of at most ``max_batch`` problems),
answers a handed-off generator from the evaluations its program made for it before the hand-off (so that nothing is
evaluated twice), records how each problem ended, and gathers the results. :class:`Rows` (a subset of the problems)
and :class:`Reply` (a call's output for them) keep the indexing in one place.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import torch

from ._requests import SYSTEM, Requests
from ._results import OptimizeResult
from ._tensors import transfer

__all__ = ["PhaseDriver", "PhaseProgram", "Reply", "Rows", "lane"]


def lane(t: torch.Tensor) -> torch.Tensor:
    """``t`` on the CPU in float64, where a program makes its decisions: cast on the CPU (MPS has no float64)."""
    return transfer(t, "cpu", torch.float64)


@dataclass(frozen=True)
class Rows:
    """Some of the problems of a batch: their numbers, on the CPU and on the solve device.

    :meth:`take` and :meth:`put` read and write their rows of a tensor with one row per problem, with the numbers on
    that tensor's device.
    """

    idx: torch.Tensor
    on_solve: torch.Tensor

    @classmethod
    def of(cls, idx: torch.Tensor, solve_device: str | torch.device) -> Rows:
        return cls(idx, idx.to(solve_device))

    def __len__(self) -> int:
        return self.idx.numel()

    def where(self, mask: torch.Tensor) -> Rows:
        """The rows for which ``mask`` (a boolean tensor with one entry per row, on the CPU) holds."""
        return Rows(self.idx[mask], self.on_solve[mask.to(self.on_solve.device)])

    def _index(self, t: torch.Tensor) -> torch.Tensor:
        return self.idx if t.device == self.idx.device else self.on_solve

    def take(self, t: torch.Tensor) -> torch.Tensor:
        return t[self._index(t)]

    def put(self, t: torch.Tensor, value: Any) -> None:
        t[self._index(t)] = value

    def tolist(self) -> list[int]:
        return self.idx.tolist()


@dataclass
class Reply:
    """The output of a call for some problems: their losses (on the CPU) and, from the system, ``g`` and ``H``."""

    kind: str
    loss: torch.Tensor
    g: torch.Tensor | None = None
    H: torch.Tensor | None = None

    def where(self, mask: torch.Tensor) -> Reply:
        """The replies of the rows for which ``mask`` (on the CPU) holds."""
        if self.g is None or self.H is None:
            return Reply(self.kind, self.loss[mask])
        return Reply(self.kind, self.loss[mask], self.g[mask.to(self.g.device)], self.H[mask.to(self.H.device)])

    def part(self, start: int, stop: int) -> Reply:
        if self.g is None or self.H is None:
            return Reply(self.kind, self.loss[start:stop])
        return Reply(self.kind, self.loss[start:stop], self.g[start:stop], self.H[start:stop])

    def row(self, j: int) -> Any:
        """Row ``j`` as a generator's request expects it: ``(loss, g, H)`` from the system, else the loss."""
        if self.kind == SYSTEM:
            assert self.g is not None and self.H is not None  # a system reply has them
            return self.loss[j], self.g[j], self.H[j]
        return self.loss[j]


Request = tuple[str, Rows, torch.Tensor]  # (kind, the problems, their points, one flat row each)


class PhaseProgram(Protocol):
    """A solver's vectorised phases, as :class:`PhaseDriver` runs them."""

    def start(self) -> list[Request]:
        """The first evaluations (of every problem at its start)."""
        ...

    def requests(self, live: Rows) -> list[Request]:
        """Advance the problems ``live`` (in the phases, not finished) to their next evaluations, and ask for them."""
        ...

    def receive(self, rows: Rows, reply: Reply) -> None:
        """Take the reply of an evaluation that ``rows`` asked for."""
        ...

    def columns(self) -> dict[str, Any]:
        """The fields of each problem's result, stacked (the rows of handed-off problems are not read)."""
        ...


class PhaseDriver:
    """Runs a :class:`PhaseProgram` on ``batch`` problems, and the generators of the problems it hands off.

    ``evaluate(kind, points, members)`` makes one batched call of ``kind`` at ``points`` (one flat row per problem)
    for the problems ``members`` and returns its :class:`Reply`; ``make_row(i, state)`` creates problem ``i``'s
    generator, resumed from ``state``.
    """

    def __init__(
        self,
        batch: int,
        evaluate: Callable[[str, torch.Tensor, list[int]], Reply],
        make_row: Callable[[int, Any], Requests[OptimizeResult]],
        *,
        solve_device: str | torch.device,
        max_batch: int | None,
    ):
        self.batch, self._evaluate, self._make_row = batch, evaluate, make_row
        self.solve_device, self.max_batch = solve_device, max_batch
        self.done = torch.zeros(batch, dtype=torch.bool)
        self.handed = torch.zeros(batch, dtype=torch.bool)
        self.converged = torch.zeros(batch, dtype=torch.bool)
        self.n_iter = torch.zeros(batch, dtype=torch.long)
        self.messages: list[str] = [""] * batch
        self.results: dict[int, OptimizeResult] = {}
        self._rows: dict[int, Requests[OptimizeResult]] = {}  # the generator of each handed-off problem
        self._pending: dict[int, Any] = {}  # its pending request
        self._kept: dict[int, list[tuple[str, torch.Tensor, Any]]] = {}  # replies it will ask for again

    def rows(self, idx: torch.Tensor) -> Rows:
        return Rows.of(idx, self.solve_device)

    def finish(self, rows: Rows, converged: bool, message: str, iterations: torch.Tensor | int) -> None:
        """Record that each problem of ``rows`` ended after ``iterations``, with ``converged`` and ``message``."""
        if not len(rows):
            return
        self.done[rows.idx], self.converged[rows.idx], self.n_iter[rows.idx] = True, converged, iterations
        for i in rows.tolist():
            self.messages[i] = message

    def hand_off(self, i: int, state: Any, kept: list[tuple[str, torch.Tensor, Any]]) -> None:
        """Hand problem ``i`` to its generator, resumed from ``state``.

        ``kept`` are the ``(kind, point, reply)`` of the evaluations already made, which it will ask for again.
        """
        self.handed[i] = True
        self._rows[i], self._kept[i] = self._make_row(i, state), kept
        self._advance(i, None, first=True)

    def _advance(self, i: int, reply: Any, first: bool = False) -> None:
        """Send ``reply`` to handed-off problem ``i`` (or start it), answering from its kept replies while it can."""
        gen, kept = self._rows[i], self._kept[i]
        while True:
            try:
                request = next(gen) if first else gen.send(reply)
            except StopIteration as stop:
                self.results[i] = stop.value
                self._pending.pop(i, None)
                return
            first = False
            hit = next(
                (k for k, (kind, x, _) in enumerate(kept) if kind == request.kind and torch.equal(x, request.x)), -1
            )
            if hit < 0:
                self._pending[i] = request
                return
            reply = kept.pop(hit)[2]

    def run(self, program: PhaseProgram) -> tuple[dict[str, Any], dict[int, OptimizeResult]]:
        """Run ``program`` to the end of every problem: the stacked columns, and the results of handed-off problems."""
        everyone = torch.arange(self.batch)
        requests = program.start()
        while requests or self._pending:
            for kind in dict.fromkeys([r[0] for r in requests] + [p.kind for p in self._pending.values()]):
                self._call(kind, [r for r in requests if r[0] == kind], program)
            requests = program.requests(self.rows(everyone[~self.done & ~self.handed]))
        assert set(self.results) == set(everyone[self.handed].tolist())
        return program.columns(), self.results

    def _call(self, kind: str, requests: list[Request], program: PhaseProgram) -> None:
        """One call of ``kind`` per chunk, on the program's problems ``requests`` and on the handed-off generators."""
        mine = torch.cat([r[1].idx for r in requests]) if requests else torch.zeros(0, dtype=torch.long)
        theirs = [i for i, request in self._pending.items() if request.kind == kind]
        points = [r[2] for r in requests] + ([torch.stack([self._pending[i].x for i in theirs])] if theirs else [])
        if not points:
            return
        members, everything = mine.tolist() + theirs, torch.cat(points)
        step = len(members) if self.max_batch is None else self.max_batch
        for start in range(0, len(members), step):
            chunk = members[start : start + step]
            reply = self._evaluate(kind, everything[start : start + len(chunk)], chunk)
            n_mine = max(0, min(len(chunk), len(mine) - start))
            if n_mine:
                program.receive(self.rows(mine[start : start + n_mine]), reply.part(0, n_mine))
            for j, i in enumerate(chunk[n_mine:], start=n_mine):
                self._pending.pop(i)
                self._advance(i, reply.row(j))
