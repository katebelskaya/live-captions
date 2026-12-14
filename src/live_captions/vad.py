"""Voice activity detection: frame models (Silero, energy) and the utterance gate built on them."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from live_captions.types import SAMPLE_RATE


class VadModel(Protocol):
    """Speech probability per frame. Implementations keep state between calls."""

    frame_samples: int

    def probabilities(self, frames: np.ndarray) -> np.ndarray: ...

    def reset(self) -> None: ...


class SileroVad:
    """Silero VAD v6, the ONNX file that ships inside faster-whisper, run frame by frame with onnxruntime.

    The model takes 512-sample frames (32 ms at 16 kHz) with the last 64 samples of the previous frame as context,
    and carries an LSTM state (h, c). Keeping context and state between calls makes streaming give the same
    probabilities as one call over the whole audio.
    """

    frame_samples = 512
    context_samples = 64

    def __init__(self, path: str | None = None) -> None:
        import onnxruntime
        from faster_whisper.utils import get_assets_path

        options = onnxruntime.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        options.log_severity_level = 4
        self._session = onnxruntime.InferenceSession(
            path or os.path.join(get_assets_path(), "silero_vad_v6.onnx"),
            providers=["CPUExecutionProvider"],
            sess_options=options,
        )
        self.reset()

    def reset(self) -> None:
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros(self.context_samples, dtype=np.float32)

    def probabilities(self, frames: np.ndarray) -> np.ndarray:
        frames = np.asarray(frames, dtype=np.float32).reshape(-1, self.frame_samples)
        if len(frames) == 0:
            return np.zeros(0, dtype=np.float32)
        contexts = np.concatenate([self._context[None, :], frames[:-1, -self.context_samples :]])
        batch = np.concatenate([contexts, frames], axis=1)
        probs, self._h, self._c = self._session.run(None, {"input": batch, "h": self._h, "c": self._c})
        self._context = frames[-1, -self.context_samples :].copy()
        return np.asarray(probs, dtype=np.float32).reshape(-1)

    @staticmethod
    def batch_reference(audio: np.ndarray) -> np.ndarray:
        """faster-whisper's own whole-audio call, kept as the reference for the streaming test."""
        from faster_whisper.vad import get_vad_model

        return np.asarray(get_vad_model()(np.asarray(audio, dtype=np.float32)), dtype=np.float32).reshape(-1)


class EnergyVad:
    """A loudness-based VAD for synthetic audio: a logistic curve over the frame level in dBFS."""

    frame_samples = 512

    def __init__(self, threshold_db: float = -40.0, slope_db: float = 3.0) -> None:
        self.threshold_db = threshold_db
        self.slope_db = slope_db

    def reset(self) -> None:
        return None

    def probabilities(self, frames: np.ndarray) -> np.ndarray:
        frames = np.asarray(frames, dtype=np.float32).reshape(-1, self.frame_samples)
        rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
        level_db = 20.0 * np.log10(rms + 1e-10)
        z = np.clip((level_db - self.threshold_db) / self.slope_db, -60.0, 60.0)
        return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


@dataclass(frozen=True)
class VadConfig:
    threshold: float = 0.5
    neg_threshold: float = 0.35
    min_silence_s: float = 0.5
    speech_pad_s: float = 0.2
    min_speech_s: float = 0.25
    # Silero's state is cleared at every utterance end and after this much silence: carried over from Polish speech,
    # it once kept English speech below 0.35 for five seconds in the evaluation's mixed stream.
    reset_after_silence_s: float = 5.0


@dataclass(frozen=True)
class GateStart:
    """An utterance starts. `audio` begins at stream time `time` and includes the pre-roll."""

    time: float
    audio: np.ndarray


@dataclass(frozen=True)
class GateAudio:
    """More audio of the current utterance."""

    samples: np.ndarray


@dataclass(frozen=True)
class GateEnd:
    """The utterance ended at stream time `time` (silence start plus pad); `speech_s` excludes pads."""

    time: float
    speech_s: float


GateEvent = GateStart | GateAudio | GateEnd


class UtteranceGate:
    """Turns a stream of audio blocks into utterances.

    Decisions are made per VAD frame (32 ms). Audio inside an utterance is forwarded as soon as it arrives, so the
    speech buffer is always complete up to the latest sample, whatever the block size.
    """

    def __init__(self, vad: VadModel, config: VadConfig | None = None, sample_rate: int = SAMPLE_RATE) -> None:
        self.vad = vad
        self.config = config or VadConfig()
        self.sample_rate = sample_rate
        self.frame = vad.frame_samples
        self._pad = round(self.config.speech_pad_s * sample_rate)
        self._ring_max = max(self._pad, self.frame) + self.frame
        self._pending = np.zeros(0, dtype=np.float32)  # the VAD decides on whole frames; the rest waits here
        self._forwarded = 0  # pending samples already sent on, so a completed frame does not send them twice
        self._evaluated = 0  # stream position of _pending[0], which gives each frame its time
        self._ring = np.zeros(0, dtype=np.float32)
        self.in_speech = False
        self._speech_start = 0.0
        self._silence_start: float | None = None
        self._quiet_since = 0.0  # stream time of the last speech frame or VAD reset
        self.resets = 0
        self.last_compute_s = 0.0

    def push(self, samples: np.ndarray) -> list[GateEvent]:
        """Feed audio; returns the utterance events and audio, in stream order."""
        out: list[GateEvent] = []
        self.last_compute_s = 0.0
        self._pending = np.concatenate([self._pending, np.asarray(samples, dtype=np.float32)])
        n_frames = len(self._pending) // self.frame
        if n_frames:
            frames = self._pending[: n_frames * self.frame].reshape(n_frames, self.frame)
            i = 0
            while i < n_frames:
                probs = self._probabilities(frames[i:])
                for j, prob in enumerate(probs):
                    if self._on_frame(frames[i + j], float(prob), out):
                        # The state was cleared: score the remaining frames again from a clean state.
                        i += j + 1
                        break
                else:
                    i = n_frames
            self._pending = self._pending[n_frames * self.frame :]
        if self.in_speech and self._forwarded < len(self._pending):
            out.append(GateAudio(self._pending[self._forwarded :].copy()))
            self._forwarded = len(self._pending)
        return out

    def _probabilities(self, frames: np.ndarray) -> np.ndarray:
        started = time.perf_counter()
        probs = self.vad.probabilities(frames)
        simulated = getattr(self.vad, "simulated_cost_s", None)
        self.last_compute_s += time.perf_counter() - started if simulated is None else simulated * len(frames)
        return probs

    def _reset_vad(self, at: float) -> None:
        self.vad.reset()
        self.resets += 1
        self._quiet_since = at

    def flush(self) -> list[GateEvent]:
        """End of stream: close an open utterance."""
        if not self.in_speech:
            return []
        end_of_audio = (self._evaluated + len(self._pending)) / self.sample_rate
        silence = self._silence_start
        end = end_of_audio if silence is None else min(end_of_audio, silence + self.config.speech_pad_s)
        speech_end = end_of_audio if silence is None else silence
        self.in_speech = False
        self._silence_start = None
        return [GateEnd(time=end, speech_s=max(0.0, speech_end - self._speech_start))]

    def _on_frame(self, frame: np.ndarray, prob: float, out: list[GateEvent]) -> bool:
        """Apply one frame; returns True when the VAD state was cleared after it."""
        cfg = self.config
        start = self._evaluated / self.sample_rate
        end = start + self.frame / self.sample_rate
        already = min(self._forwarded, self.frame)
        self._forwarded -= already
        cleared = False
        if prob >= cfg.threshold:
            self._quiet_since = end
        if not self.in_speech:
            if prob >= cfg.threshold:
                pad = min(self._pad, len(self._ring))
                preroll = self._ring[len(self._ring) - pad :]
                out.append(GateStart(time=start - pad / self.sample_rate, audio=np.concatenate([preroll, frame])))
                self.in_speech = True
                self._speech_start = start
                self._silence_start = None
            elif end - self._quiet_since >= cfg.reset_after_silence_s:
                self._reset_vad(end)
                cleared = True
        else:
            if already < self.frame:
                out.append(GateAudio(frame[already:].copy()))
            if prob >= cfg.threshold:
                self._silence_start = None
            elif prob < cfg.neg_threshold:
                if self._silence_start is None:
                    self._silence_start = start
                if end - self._silence_start >= cfg.min_silence_s - 1e-9:
                    out.append(
                        GateEnd(
                            time=self._silence_start + cfg.speech_pad_s,
                            speech_s=self._silence_start - self._speech_start,
                        )
                    )
                    self.in_speech = False
                    self._silence_start = None
                    self._reset_vad(end)
                    cleared = True
        self._ring = np.concatenate([self._ring, frame])[-self._ring_max :]
        self._evaluated += self.frame
        return cleared
