"""A1: file blocks cover the audio; simulate() feeds every sample once and never early."""

from __future__ import annotations

import numpy as np
import pytest

from live_captions.clock import VirtualClock
from live_captions.simulate import simulate
from live_captions.sources import FileSource, load_audio
from live_captions.types import SAMPLE_RATE
from tests.helpers import tone, write_wav

BLOCK = 1600


class RecordingEngine:
    """Stands in for CaptionEngine: records what simulate() feeds and when."""

    def __init__(self, slow_every: int = 0, slow_s: float = 0.0) -> None:
        self.clock = VirtualClock()
        self.feeds: list[tuple[float, np.ndarray]] = []
        self.finished_at: float | None = None
        self.slow_every = slow_every
        self.slow_s = slow_s

    def feed(self, samples: np.ndarray) -> list:
        self.feeds.append((self.clock.now(), samples.copy()))
        if self.slow_every and len(self.feeds) % self.slow_every == 0:
            self.clock.charge(self.slow_s)
        return []

    def finish(self) -> list:
        self.finished_at = self.clock.now()
        return []


def test_file_blocks_cover_the_audio(tmp_path):
    path = write_wav(tmp_path / "a.wav", tone(2.35))
    blocks = list(FileSource(path, realtime=False, block_s=0.1))
    assert all(len(b) == BLOCK for b in blocks[:-1])
    assert 0 < len(blocks[-1]) <= BLOCK
    joined = np.concatenate(blocks)
    reference = load_audio(path)
    assert len(joined) == len(reference) == int(2.35 * SAMPLE_RATE)
    assert np.allclose(joined, reference)
    assert joined.dtype == np.float32


def test_load_audio_resamples_to_16k(tmp_path):
    path = write_wav(tmp_path / "b.wav", tone(1.0)[::2], sample_rate=8000)
    audio = load_audio(path)
    assert abs(len(audio) - SAMPLE_RATE) <= SAMPLE_RATE * 0.01


def test_simulate_feeds_every_sample_once_in_order():
    audio = (np.arange(int(2.37 * SAMPLE_RATE)) % 997).astype(np.float32)
    engine = RecordingEngine()
    simulate(audio, engine, block_s=0.1)
    joined = np.concatenate([s for _, s in engine.feeds])
    assert np.array_equal(joined, audio)


@pytest.mark.parametrize(("slow_every", "slow_s"), [(0, 0.0), (5, 0.35), (3, 1.7)])
def test_simulate_never_feeds_audio_before_it_arrives(slow_every, slow_s):
    audio = np.zeros(int(3.05 * SAMPLE_RATE), np.float32)
    engine = RecordingEngine(slow_every, slow_s)
    simulate(audio, engine, block_s=0.1)
    fed = 0
    for at, samples in engine.feeds:
        fed += len(samples)
        assert fed / SAMPLE_RATE <= at + 1e-9
    assert fed == len(audio)


def test_zero_cost_feeds_one_block_each_at_its_arrival():
    audio = np.zeros(int(1.0 * SAMPLE_RATE), np.float32)
    engine = RecordingEngine()
    simulate(audio, engine, block_s=0.1)
    assert [len(s) for _, s in engine.feeds] == [BLOCK] * 10
    assert [at for at, _ in engine.feeds] == pytest.approx([0.1 * (i + 1) for i in range(10)])


def test_slow_step_makes_the_next_feed_take_the_backlog():
    audio = np.zeros(int(3.0 * SAMPLE_RATE), np.float32)
    engine = RecordingEngine(slow_every=5, slow_s=0.35)
    simulate(audio, engine, block_s=0.1)
    sizes = [len(s) for _, s in engine.feeds]
    # The fifth feed ends at 0.5 s and costs 0.35 s; by 0.85 s the blocks ending at 0.6, 0.7 and
    # 0.8 s have arrived, so the sixth feed takes all three.
    assert sizes[5] == 3 * BLOCK
    times = [at for at, _ in engine.feeds]
    assert times == sorted(times)


def test_simulate_calls_finish_after_the_last_block():
    audio = np.zeros(int(1.25 * SAMPLE_RATE), np.float32)
    engine = RecordingEngine()
    simulate(audio, engine, block_s=0.1)
    assert engine.finished_at is not None
    assert engine.finished_at >= 1.25 - 1e-9
