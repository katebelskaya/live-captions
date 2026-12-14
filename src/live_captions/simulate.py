"""Drivers: computation-aware simulation on a virtual clock, and the live loop on a real clock."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Protocol

import numpy as np

from live_captions.clock import VirtualClock
from live_captions.types import SAMPLE_RATE, CaptionUpdate

OnUpdate = Callable[[CaptionUpdate], None]


class Engine(Protocol):
    clock: object

    def feed(self, samples: np.ndarray) -> list[CaptionUpdate]: ...

    def finish(self) -> list[CaptionUpdate]: ...


class BlockSource(Protocol):
    def read(self, timeout: float | None = None) -> np.ndarray | None: ...


def simulate(
    audio: np.ndarray,
    engine: Engine,
    *,
    block_s: float = 0.1,
    sample_rate: int = SAMPLE_RATE,
    on_update: OnUpdate | None = None,
) -> list[CaptionUpdate]:
    """Play `audio` through `engine` as if it arrived in real time, without waiting.

    Block j arrives at clock time (j + 1) * block_s. The engine charges its compute time to the virtual clock;
    while it is busy, blocks queue up, and the next step takes all of them, exactly as a live run would.
    """
    clock = engine.clock
    if not isinstance(clock, VirtualClock):
        raise TypeError("simulate() needs an engine with a VirtualClock")
    block = max(1, round(block_s * sample_rate))
    n = len(audio)
    updates: list[CaptionUpdate] = []

    def emit(items: list[CaptionUpdate]) -> None:
        updates.extend(items)
        if on_update:
            for item in items:
                on_update(item)

    pos = 0
    while pos < n:
        end = min(pos + block, n)
        clock.advance_to(end / sample_rate)
        arrived = int(clock.now() * sample_rate + 1e-6)
        while end < n and min(end + block, n) <= arrived:
            end = min(end + block, n)
        emit(engine.feed(audio[pos:end]))
        pos = end
    clock.advance_to(n / sample_rate)
    emit(engine.finish())
    return updates


def run_live(
    source: BlockSource,
    engine: Engine,
    *,
    on_update: OnUpdate | None = None,
    stop: threading.Event | None = None,
) -> list[CaptionUpdate]:
    """Feed a live source into the engine until it ends or `stop` is set.

    Each step takes everything that arrived while the engine was busy, so a slow decode adds latency but never
    drops audio.
    """
    updates: list[CaptionUpdate] = []

    def emit(items: list[CaptionUpdate]) -> None:
        updates.extend(items)
        if on_update:
            for item in items:
                on_update(item)

    while stop is None or not stop.is_set():
        block = source.read(timeout=0.25)
        if block is None:
            break
        if len(block):
            emit(engine.feed(block))
    emit(engine.finish())
    return updates
