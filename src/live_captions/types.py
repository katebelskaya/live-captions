"""Shared data types.

Two time axes run through the package. `start` and `end` are stream time: seconds into the audio. `time`, `at`
and the `*_at` fields are clock time: seconds since the stream started on the processing clock, real or virtual.
"""

from __future__ import annotations

from dataclasses import dataclass

SAMPLE_RATE = 16_000


@dataclass(frozen=True, slots=True)
class Word:
    """A recognized word with its position in the audio (stream time)."""

    text: str
    start: float
    end: float
    probability: float = 1.0


@dataclass(frozen=True, slots=True)
class CommittedWord:
    """A word that will not change any more, with the clock times a viewer saw it."""

    text: str
    start: float
    end: float
    shown_at: float
    committed_at: float
    language: str | None
    utterance: int

    @property
    def partial_latency(self) -> float:
        """Seconds from the end of the word in the audio to its appearance on screen."""
        return self.shown_at - self.end

    @property
    def final_latency(self) -> float:
        """Seconds from the end of the word in the audio to the moment it became final."""
        return self.committed_at - self.end


@dataclass(frozen=True, slots=True)
class AsrResult:
    words: list[Word]
    language: str
    compute_s: float | None = None  # simulated backends report a cost; real ones are timed


@dataclass(frozen=True, slots=True)
class LanguageGuess:
    language: str
    probabilities: dict[str, float]
    compute_s: float | None = None


@dataclass(frozen=True, slots=True)
class CaptionUpdate:
    """One change of the display."""

    seq: int
    time: float
    committed: tuple[CommittedWord, ...]
    partial: tuple[Word, ...]
    language: str | None
    final: bool
