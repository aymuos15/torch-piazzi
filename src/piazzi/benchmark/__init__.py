"""Benchmark problems for the solvers of piazzi.

``import piazzi`` does not load this subpackage: ``import piazzi.benchmark`` does. Problems are named
``"<family>.<problem>"`` (``"mgh.pb12"``) and come from :func:`get_problem`.
"""

from ._problem import BenchmarkProblem
from ._registry import get_problem, list_problems

__all__ = ["BenchmarkProblem", "get_problem", "list_problems"]
