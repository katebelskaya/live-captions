"""Scripted stand-ins for offline runs: an ASR, VAD probabilities and synthetic speech-like audio.

The scripted ASR is an oracle: it knows which words are spoken when. It returns the words whose audio has fully
arrived, and (in "truncate" mode) a cut-off form of the word still being spoken, the way a real recognizer guesses
at the edge of its buffer. That exercises stabilization without a model.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from live_captions.types import SAMPLE_RATE, AsrResult, LanguageGuess, Word


@dataclass(frozen=True)
class ScriptWord:
    text: str
    start: float
    end: float
    language: str = "en"


def word_duration(text: str) -> float:
    """Rough spoken length of a word, about 150 to 170 words per minute."""
    return 0.12 + 0.05 * len(text)


def timed_script(
    sentences: Sequence[tuple[str, str]],
    *,
    start_s: float = 0.6,
    gap_s: float = 0.08,
    pause_s: float = 1.2,
) -> list[ScriptWord]:
    """Lay out (language, sentence) pairs in time: words separated by `gap_s`, sentences by `pause_s`."""
    words: list[ScriptWord] = []
    t = start_s
    for language, sentence in sentences:
        for token in sentence.split():
            end = t + word_duration(token)
            words.append(ScriptWord(token, round(t, 4), round(end, 4), language))
            t = end + gap_s
        t += pause_s - gap_s
    return words


def speech_regions(script: Sequence[ScriptWord], join_s: float = 0.3) -> list[tuple[float, float]]:
    """Merge words closer than `join_s` into speech regions."""
    regions: list[tuple[float, float]] = []
    for w in script:
        if regions and w.start - regions[-1][1] < join_s:
            regions[-1] = (regions[-1][0], w.end)
        else:
            regions.append((w.start, w.end))
    return regions


class ScriptedVad:
    """VAD probabilities read from a list, one per frame; 0.0 after the list ends. Costs nothing."""

    frame_samples = 512
    simulated_cost_s = 0.0

    def __init__(self, probs: Sequence[float]) -> None:
        self._probs = list(probs)
        self._i = 0
        self.resets = 0

    def reset(self) -> None:
        # The script is a timeline, so a reset does not rewind it.
        self.resets += 1

    def probabilities(self, frames: np.ndarray) -> np.ndarray:
        k = len(frames)
        out = [self._probs[i] if i < len(self._probs) else 0.0 for i in range(self._i, self._i + k)]
        self._i += k
        return np.asarray(out, dtype=np.float32)


class ScriptedAsr:
    """An oracle ASR over a timed script.

    A word is returned when its audio is complete inside the buffer. With `partial="truncate"`, a word cut by the
    buffer end is returned shortened once at least half of it is heard. Decoding in the wrong language returns the
    word reversed, so a wrong language guess shows up as wrong text. `cost_s + cost_per_audio_s * seconds` is
    reported as compute time, which a virtual clock adds instead of timing the call.
    """

    def __init__(
        self,
        script: Sequence[ScriptWord],
        *,
        partial: Literal["drop", "truncate"] = "drop",
        cost_s: float = 0.0,
        cost_per_audio_s: float = 0.0,
        name: str = "scripted",
    ) -> None:
        self.script = list(script)
        self.partial = partial
        self.cost_s = cost_s
        self.cost_per_audio_s = cost_per_audio_s
        self.name = name
        self.transcribe_calls: list[dict] = []
        self.detect_calls: list[dict] = []

    def _cost(self, duration_s: float) -> float:
        return self.cost_s + self.cost_per_audio_s * duration_s

    def transcribe(self, audio: np.ndarray, *, offset: float, language: str, prompt: str) -> AsrResult:
        duration = len(audio) / SAMPLE_RATE
        end = offset + duration
        self.transcribe_calls.append({"offset": offset, "duration_s": duration, "language": language, "prompt": prompt})
        words: list[Word] = []
        for sw in self.script:
            if sw.start < offset - 0.02 or sw.start >= end:
                continue
            text = sw.text if sw.language == language else sw.text[::-1]
            if sw.end <= end + 1e-9:
                words.append(Word(text, sw.start, sw.end))
            elif self.partial == "truncate":
                heard = (end - sw.start) / (sw.end - sw.start)
                if heard >= 0.5:
                    cut = max(1, math.ceil(len(text) * heard - 1e-9))
                    words.append(Word(text[:cut], sw.start, end))
        return AsrResult(words=words, language=language, compute_s=self._cost(duration))

    def detect_language(self, audio: np.ndarray, *, offset: float, allowed: Sequence[str]) -> LanguageGuess:
        duration = len(audio) / SAMPLE_RATE
        end = offset + duration
        self.detect_calls.append({"offset": offset, "duration_s": duration})
        weight = dict.fromkeys(allowed, 0.0)
        for sw in self.script:
            overlap = min(sw.end, end) - max(sw.start, offset)
            if overlap > 0 and sw.language in weight:
                weight[sw.language] += overlap
        total = sum(weight.values())
        probs = {k: (v / total if total else 1.0 / len(allowed)) for k, v in weight.items()}
        best = max(allowed, key=lambda k: probs[k])
        return LanguageGuess(best, probs, compute_s=0.0)


def synthesize(script: Sequence[ScriptWord], total_s: float, seed: int = 0) -> np.ndarray:
    """Speech-like audio for a script: a voiced burst per word over a quiet noise floor.

    Each burst is a harmonic tone with a varying pitch and a 15 ms fade in and out. Nothing here is real speech;
    it exists so the energy VAD sees utterances where the script has them.
    """
    rng = np.random.default_rng(seed)
    n = int(total_s * SAMPLE_RATE)
    audio = (rng.standard_normal(n) * 10 ** (-62 / 20)).astype(np.float32)
    fade = int(0.015 * SAMPLE_RATE)
    for i, w in enumerate(script):
        a, b = int(w.start * SAMPLE_RATE), min(n, int(w.end * SAMPLE_RATE))
        if b <= a:
            continue
        t = np.arange(b - a) / SAMPLE_RATE
        f0 = 120 + 40 * ((i * 7) % 5) / 4 + 15 * np.sin(2 * np.pi * 2.5 * t)
        phase = 2 * np.pi * np.cumsum(f0) / SAMPLE_RATE
        burst = sum(np.sin(k * phase) / k for k in range(1, 6))
        envelope = np.ones(b - a)
        ramp = min(fade, (b - a) // 2)
        if ramp:
            envelope[:ramp] = np.linspace(0, 1, ramp)
            envelope[-ramp:] = np.linspace(1, 0, ramp)
        audio[a:b] += (0.2 * burst * envelope).astype(np.float32)
    return audio
