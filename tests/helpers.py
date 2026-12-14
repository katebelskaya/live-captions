"""Small builders shared by the tests."""

from __future__ import annotations

import wave
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from live_captions.types import SAMPLE_RATE, Word

FRAME = 512
FRAME_S = FRAME / SAMPLE_RATE
FIXTURES = Path(__file__).parent / "fixtures"


def w(text: str, start: float, end: float) -> Word:
    return Word(text=text, start=start, end=end)


def probs_for(regions: Sequence[tuple[float, float]], total_s: float, speech: float = 0.9) -> list[float]:
    """Frame probabilities: `speech` for frames that overlap a region, 0.0 elsewhere."""
    n = int(np.ceil(total_s / FRAME_S))
    out = []
    for i in range(n):
        a, b = i * FRAME_S, (i + 1) * FRAME_S
        inside = any(a < end and b > start for start, end in regions)
        out.append(speech if inside else 0.0)
    return out


def write_wav(path: Path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> Path:
    pcm = np.clip(audio, -1.0, 1.0)
    pcm = (pcm * 32767).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes(pcm.tobytes())
    return path


def tone(duration_s: float, freq: float = 200.0, level: float = 0.3) -> np.ndarray:
    t = np.arange(int(duration_s * SAMPLE_RATE)) / SAMPLE_RATE
    return (level * np.sin(2 * np.pi * freq * t)).astype(np.float32)
