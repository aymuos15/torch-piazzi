"""Where the datasets of the benchmarks are cached, and how they are downloaded."""

from __future__ import annotations

import os
import sys
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path


def _checkout_root() -> Path | None:
    """The root of the clone of the repository that this piazzi was imported from, or ``None`` if it is installed."""
    root = Path(__file__).resolve().parents[3]  # <root>/src/piazzi/benchmark/_data.py
    return root if (root / "pyproject.toml").exists() and (root / "data" / "README.md").exists() else None


def _user_cache_dir() -> Path:
    """The per-user cache folder for piazzi: ``~/Library/Caches``, ``%LOCALAPPDATA%`` or ``$XDG_CACHE_HOME``."""
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    elif sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "piazzi"


def data_dir() -> Path:
    """The folder where datasets are cached.

    This is ``PIAZZI_DATA_DIR`` if it is set; otherwise ``data/downloads`` of the repository when piazzi runs from a
    clone of it (see ``data/README.md``); otherwise a per-user cache folder. It never depends on the working
    directory, so an installed piazzi does not write into the folder that Python was started from.
    """
    if "PIAZZI_DATA_DIR" in os.environ:
        return Path(os.environ["PIAZZI_DATA_DIR"])
    root = _checkout_root()
    return root / "data" / "downloads" if root is not None else _user_cache_dir() / "downloads"


def fetch(url: str, path: Path, is_valid: Callable[[bytes], bool] = lambda content: True, attempts: int = 3) -> Path:
    """Download ``url`` to ``path`` unless a valid file is there, and return ``path``.

    A partial download never passes for the file: it is written next to the target and renamed.

    Args:
        url (str): The URL.
        path (Path): The cached file.
        is_valid (Callable, optional): Tells whether the content is the expected file, for a server that answers
            with an error page. Default: accepts everything.
        attempts (int, optional): How many times to try. Default: ``3``
    """
    if path.exists() and is_valid(path.read_bytes()):
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    # Some servers (NIST's) refuse the default Python User-Agent.
    request = urllib.request.Request(url, headers={"User-Agent": "piazzi-benchmark"})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                content = response.read()
            if not is_valid(content):
                raise ValueError(f"{url} is not the expected file")
            part = path.with_name(path.name + ".part")
            part.write_bytes(content)
            os.replace(part, path)
            return path
        except (OSError, ValueError):  # a network error, or an unexpected page: retry
            if attempt == attempts - 1:
                raise
            time.sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")
