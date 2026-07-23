"""Safe sync/async boundary helpers."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import TypeVar

from cyra.exceptions import AsyncContextError

T = TypeVar("T")


def run_sync(coroutine: Coroutine[object, object, T]) -> T:
    """Run a coroutine from synchronous code.

    Raises:
        AsyncContextError: If called while an event loop is already running.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine)
    coroutine.close()
    raise AsyncContextError(
        "A synchronous Cyra method was called inside an active event loop. "
        "Use its *_async counterpart instead."
    )
