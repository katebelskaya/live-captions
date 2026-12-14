"""Clocks. The engine never reads the wall clock directly, so tests and evaluation can run faster than real time."""

from __future__ import annotations

import time


class VirtualClock:
    """A clock that moves only when told: by compute time charged to it or by waiting for audio."""

    def __init__(self, start: float = 0.0) -> None:
        self._now = start

    def now(self) -> float:
        return self._now

    def charge(self, seconds: float) -> None:
        if seconds > 0:
            self._now += seconds

    def advance_to(self, t: float) -> None:
        if t > self._now:
            self._now = t


class RealClock:
    """Seconds since `restart()`, from a monotonic clock. Compute time passes on its own."""

    def __init__(self) -> None:
        self._t0 = time.monotonic()

    def restart(self) -> None:
        self._t0 = time.monotonic()

    def now(self) -> float:
        return time.monotonic() - self._t0

    def charge(self, seconds: float) -> None:
        return None
