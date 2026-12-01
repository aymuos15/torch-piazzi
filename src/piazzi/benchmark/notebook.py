"""Setup shared by the example notebooks: the defaults, the table and source displays, the smoke flag.

Each notebook starts with ``from piazzi.benchmark.notebook import SMOKE, setup, show_table`` and calls ``setup()``, so
that the notebooks share one configuration instead of a copy each. This module needs matplotlib and IPython, which the
rest of piazzi does not: ``import piazzi.benchmark`` does not load it.
"""

from __future__ import annotations

import inspect
import os
from collections.abc import Callable, Iterable, Sequence

import matplotlib.pyplot as plt
import torch
from IPython.display import Markdown, display

# CI only checks that the notebooks run: scripts/execute_notebooks.py --smoke caps the iterations of the slow ones.
SMOKE = os.environ.get("PIAZZI_NOTEBOOK_SMOKE") == "1"


def setup(
    figsize: tuple[float, float] | None = (10, 6),
    legend_fontsize: float | None = 12,
    labelsize: float | None = 14,
    dtype: torch.dtype | None = torch.float64,
) -> None:
    """Apply the defaults that the notebooks share; ``None`` leaves a setting at its library default.

    Args:
        figsize (tuple of float, optional): The default figure size. Default: ``(10, 6)``
        legend_fontsize (float, optional): The font size of legends. Default: ``12``
        labelsize (float, optional): The font size of axis labels. Default: ``14``
        dtype (torch.dtype, optional): The default dtype of PyTorch. Default: ``torch.float64``
    """
    if dtype is not None:
        torch.set_default_dtype(dtype)
    if figsize is not None:
        plt.rcParams["figure.figsize"] = figsize
    if legend_fontsize is not None:
        plt.rcParams["legend.fontsize"] = legend_fontsize
    if labelsize is not None:
        plt.rcParams["axes.labelsize"] = labelsize


def show_table(
    header: Sequence[str], rows: Iterable[Iterable[object]], align: str | None = None, caption: str | None = None
) -> None:
    """Display a Markdown table.

    Args:
        header (sequence of str): The column names.
        rows (sequence of sequence): The cells of each row, shown with ``str``.
        align (str, optional): One ``"l"`` or ``"r"`` per column. Default: ``None``, all left.
        caption (str, optional): A line of text above the table. Default: ``None``
    """
    align = align or "l" * len(header)
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---:" if a == "r" else "---" for a in align) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    display(Markdown((f"{caption}\n\n" if caption else "") + "\n".join(lines)))


def show_source(*objects: Callable) -> None:
    """Display the source of functions as code, for the code that a notebook explains but does not repeat.

    Args:
        *objects (Callable): The functions, shown one after the other.
    """
    code = "\n\n".join(inspect.getsource(obj).rstrip() for obj in objects)
    display(Markdown(f"```python\n{code}\n```"))
