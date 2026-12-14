"""A14: microphone and paced file sources."""

from __future__ import annotations

import sys
import threading
import time
import types
from typing import ClassVar

import numpy as np

from live_captions.sources import FileSource, MicSource
from tests.helpers import tone, write_wav


class FakeInputStream:
    """Stands in for sounddevice.InputStream: delivers five numbered blocks from a thread."""

    instances: ClassVar[list[FakeInputStream]] = []

    def __init__(self, *, samplerate, channels, dtype, blocksize, callback, device=None):
        assert samplerate == 16000
        assert channels == 1
        assert dtype == "float32"
        self.blocksize = blocksize
        self.callback = callback
        self.stopped = False
        FakeInputStream.instances.append(self)

    def start(self):
        def deliver():
            for i in range(5):
                block = np.full((self.blocksize, 1), float(i), dtype=np.float32)
                self.callback(block, self.blocksize, None, None)
                time.sleep(0.01)

        threading.Thread(target=deliver, daemon=True).start()

    def stop(self):
        self.stopped = True

    def close(self):
        pass


def test_mic_source_delivers_blocks_in_order(monkeypatch):
    monkeypatch.setitem(sys.modules, "sounddevice", types.SimpleNamespace(InputStream=FakeInputStream))
    source = MicSource(block_s=0.1)
    received = []
    with source:
        while sum(len(b) for b in received) < 5 * 1600:
            block = source.read(timeout=2.0)
            assert block is not None
            received.append(block)
    joined = np.concatenate(received)
    assert joined.dtype == np.float32
    assert [joined[i * 1600] for i in range(5)] == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert FakeInputStream.instances[-1].stopped


def test_paced_file_source_takes_real_time(tmp_path):
    path = write_wav(tmp_path / "t.wav", tone(0.3))
    source = FileSource(path, realtime=True, block_s=0.05)
    started = time.monotonic()
    total = 0
    with source:
        while (block := source.read(timeout=2.0)) is not None:
            total += len(block)
    assert total == int(0.3 * 16000)
    assert time.monotonic() - started >= 0.25
