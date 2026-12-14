"""Audio inputs: files (decoded with PyAV, optionally paced in real time) and the microphone."""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from live_captions.types import SAMPLE_RATE

_END = object()


def load_audio(path: str | Path) -> np.ndarray:
    """Decode any audio file to 16 kHz mono float32 with PyAV (no ffmpeg binary needed).

    faster-whisper has its own `decode_audio`, but version 1.2.1 passes an argument that PyAV 15 and later
    reject, so the package decodes here and hands arrays to the model.
    """
    import av

    resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
    chunks: list[np.ndarray] = []
    with av.open(str(path), mode="r") as container:
        stream = container.streams.audio[0]
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32, copy=False)


class _QueuedSource:
    """Blocks arrive on a queue from a producer thread; `read()` returns everything queued so far."""

    def __init__(self, block_s: float) -> None:
        self.block_samples = max(1, round(block_s * SAMPLE_RATE))
        self._queue: queue.Queue = queue.Queue()
        self._ended = False

    def read(self, timeout: float | None = None) -> np.ndarray | None:
        """All audio queued since the last read (waits up to `timeout` for some).

        Returns an empty array on timeout and None once the source has ended and been drained.
        """
        if self._ended and self._queue.empty():
            return None
        try:
            item = self._queue.get(timeout=timeout)
        except queue.Empty:
            return np.zeros(0, dtype=np.float32)
        chunks = []
        while True:
            if item is _END:
                self._ended = True
                break
            chunks.append(item)
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
        if not chunks:
            return None
        return np.concatenate(chunks)

    def start(self) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()


class ArraySource(_QueuedSource):
    """Plays an array in blocks: paced in real time for live display, or as fast as possible."""

    def __init__(self, audio: np.ndarray, *, realtime: bool = True, block_s: float = 0.1) -> None:
        super().__init__(block_s)
        self.audio = np.asarray(audio, dtype=np.float32)
        self.realtime = realtime
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __iter__(self) -> Iterator[np.ndarray]:
        for i in range(0, len(self.audio), self.block_samples):
            yield self.audio[i : i + self.block_samples]

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._produce, name="array-source", daemon=True)
        self._thread.start()

    def _produce(self) -> None:
        started = time.monotonic()
        for i, block in enumerate(self):
            if self._stop.is_set():
                break
            if self.realtime:
                due = started + (i * self.block_samples + len(block)) / SAMPLE_RATE
                delay = due - time.monotonic()
                if delay > 0 and self._stop.wait(delay):
                    break
            self._queue.put(block)
        self._queue.put(_END)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


class FileSource(ArraySource):
    """An audio file, decoded once, then played like `ArraySource`."""

    def __init__(self, path: str | Path, *, realtime: bool = True, block_s: float = 0.1) -> None:
        super().__init__(load_audio(path), realtime=realtime, block_s=block_s)
        self.path = Path(path)


class MicSource(_QueuedSource):
    """The default (or a chosen) microphone through sounddevice. Needs the `mic` extra and PortAudio."""

    def __init__(self, device: int | str | None = None, block_s: float = 0.1) -> None:
        super().__init__(block_s)
        self.device = device
        self._stream = None

    def _callback(self, block, frames, time_info, status) -> None:  # PortAudio's thread: copy and queue, never block
        self._queue.put(np.array(block[:, 0], dtype=np.float32, copy=True))

    def start(self) -> None:
        try:
            import sounddevice
        except (ImportError, OSError) as error:  # OSError: PortAudio library missing
            raise RuntimeError(
                "Microphone input needs the 'mic' extra and PortAudio: `uv sync --extra mic` and, on "
                "Debian or Ubuntu, `sudo apt install libportaudio2`."
            ) from error
        self._stream = sounddevice.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=self.block_samples,
            callback=self._callback,
            device=self.device,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        self._queue.put(_END)
