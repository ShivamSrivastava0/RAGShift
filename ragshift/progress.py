"""Progress events from the engine, independent of how (or whether) they are shown.

The core reports what it is doing through a `Reporter`; the CLI passes one that draws
spinners and bars, library users get the silent default or pass their own.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager


class Reporter:
    """Silent by default. Subclass and override to display progress."""

    def step(self, message: str) -> None:
        """A new stage started (e.g. "setup 3/8: new chunker")."""

    @contextmanager
    def task(self, description: str, total: int) -> Iterator[Callable[[int], None]]:
        """A measurable job of `total` units; the yielded function advances it."""
        yield lambda n: None


SILENT = Reporter()
