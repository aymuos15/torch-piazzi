"""The registry of benchmark problems: canonical names, aliases and lazy construction."""

from __future__ import annotations

import difflib

import torch

from . import _bal, _mgh, _nist, _scipy
from ._problem import BenchmarkProblem, Builder

# Canonical name -> function that builds the problem. A family adds its problems here.
_BUILDERS: dict[str, Builder] = {**_scipy.BUILDERS, **_mgh.BUILDERS, **_nist.BUILDERS, **_bal.BUILDERS}

# Alias -> canonical name. An alias is another name for the same problem, never a second problem.
_ALIASES: dict[str, str] = {
    "mgh.pb1": "scipy.rosen",  # Rosenbrock from (-1.2, 1) is problem 1 of Moré, Garbow and Hillstrom
}


def _in_family(name: str, family: str) -> bool:
    return name == family or name.startswith(family + ".")


def _resolve(name: str) -> str:
    canonical = _ALIASES.get(name, name)
    if canonical not in _BUILDERS:
        known = [*_BUILDERS, *_ALIASES]
        close = difflib.get_close_matches(name, known, n=3)
        hint = f"; did you mean {', '.join(repr(c) for c in close)}?" if close else ""
        raise ValueError(f"unknown benchmark problem {name!r}{hint} (see list_problems())")
    return canonical


def get_problem(
    name: str, *, dtype: torch.dtype = torch.float64, device: torch.device | str | None = None, **parameters
) -> BenchmarkProblem:
    """Return a benchmark problem by name.

    The name is ``"<family>.<problem>"``, such as ``"mgh.pb12"``, or an alias of one: :func:`list_problems` shows
    both. A problem that needs data downloads it on first use and caches it.

    Args:
        name (str): The canonical name or an alias.

    Keyword Args:
        dtype (torch.dtype, optional): The dtype of the starting point and the bounds. Default: ``torch.float64``
        device (torch.device or str, optional): The device of the starting point and the bounds. Default: the
            default device of PyTorch.
        **parameters: The parameters of a problem that has some, such as ``n`` for ``"scipy.rosen"``.

    Returns:
        BenchmarkProblem: The problem, under its canonical name.

    Raises:
        ValueError: If there is no such problem.

    Example::

        >>> import piazzi.benchmark
        >>> pb = piazzi.benchmark.get_problem("mgh.pb12")
        >>> pb.name, pb.n, pb.x0.tolist()
        ('mgh.pb12', 3, [0.0, 9.5, 20.0])
        >>> res = piazzi.least_squares(pb.fun, pb.x0, method="trf", bounds=pb.bounds)
        >>> pb.log_relative_error(res.fun.item()) > 4
        True
    """
    return _BUILDERS[_resolve(name)](dtype, device, **parameters)


def list_problems(family: str | None = None) -> dict[str, tuple[str, ...]]:
    """List the benchmark problems with their aliases.

    Args:
        family (str, optional): Only the problems of this family, such as ``"mgh"`` or ``"nist.strd"``: those with a
            canonical name or an alias in it. Default: ``None``, all families.

    Returns:
        dict: The canonical name of each problem, in order, mapped to a tuple of its aliases (empty if it has none).
        Iterate over the dict for the canonical names; every key and every alias is accepted by
        :func:`piazzi.benchmark.get_problem`.

    Example::

        >>> import piazzi.benchmark
        >>> names = piazzi.benchmark.list_problems("mgh")
        >>> list(names)[:2]
        ['scipy.rosen', 'mgh.pb3']
        >>> names["scipy.rosen"]
        ('mgh.pb1',)
    """
    listing = {name: tuple(alias for alias, target in _ALIASES.items() if target == name) for name in _BUILDERS}
    if family is None:
        return listing
    return {name: aliases for name, aliases in listing.items() if any(_in_family(n, family) for n in (name, *aliases))}
