"""
utils/timing.py: a generic wall-clock timing decorator with no I/O coupling.
"""

import time
from typing import Any, Callable, Tuple, TypeVar

_R = TypeVar("_R")


def time_elapsed_wrapper(fnc: Callable[..., _R]) -> Callable[..., Tuple[_R, float]]:
    """Wrap `fnc` so each call returns `(result, elapsed_seconds)` (time.time() delta)."""

    def wrapper(*args: Any, **kwargs: Any) -> Tuple[_R, float]:
        start = time.time()
        result = fnc(*args, **kwargs)
        elapsed = time.time() - start
        return result, elapsed

    return wrapper
