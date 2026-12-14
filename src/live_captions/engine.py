"""The streaming caption engine: VAD gate, decode cadence, LocalAgreement, buffer trimming, language choice."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from live_captions.clock import VirtualClock
from live_captions.stabilizer import LocalAgreement, Pending
from live_captions.text import common_prefix_len, word_key
from live_captions.types import SAMPLE_RATE, AsrResult, CaptionUpdate, CommittedWord, LanguageGuess, Word
from live_captions.vad import GateAudio, GateEnd, GateStart, UtteranceGate, VadConfig, VadModel

SENTENCE_END = (".", "?", "!", "…")


class AsrBackend(Protocol):
    name: str

    def transcribe(self, audio: np.ndarray, *, offset: float, language: str, prompt: str) -> AsrResult: ...

    def detect_language(self, audio: np.ndarray, *, offset: float, allowed: Sequence[str]) -> LanguageGuess: ...


class Clock(Protocol):
    def now(self) -> float: ...

    def charge(self, seconds: float) -> None: ...


@dataclass(frozen=True)
class EngineConfig:
    sample_rate: int = SAMPLE_RATE
    min_chunk_s: float = 1.0
    agreement: int = 2
    vad: VadConfig = field(default_factory=VadConfig)
    trim_s: float = 15.0
    max_buffer_s: float = 25.0
    prompt_chars: int = 0  # off: with small models a prompt carries recognition errors forward (README)
    lang_lock_s: float = 2.0
    languages: tuple[str, ...] = ("pl", "en")


@dataclass(frozen=True)
class DecodeRecord:
    at: float  # clock time when the decode started
    offset: float  # stream time of the buffer start
    duration_s: float
    language: str
    prompt: str
    final: bool
    compute_s: float


@dataclass
class UtteranceRecord:
    index: int
    start: float  # stream time, including pre-roll
    end: float | None = None
    language: str | None = None


class Transcript:
    """Everything a viewer saw: updates, committed words, and how many displayed words were taken back."""

    def __init__(self) -> None:
        self.words: list[CommittedWord] = []
        self.updates: list[CaptionUpdate] = []
        self.erased_words = 0
        self._tail_keys: list[str] = []

    def apply(self, update: CaptionUpdate) -> None:
        current = [word_key(w.text) for w in update.committed] + [word_key(w.text) for w in update.partial]
        self.erased_words += len(self._tail_keys) - common_prefix_len(self._tail_keys, current)
        self._tail_keys = [word_key(w.text) for w in update.partial]
        self.words.extend(update.committed)
        self.updates.append(update)

    def text(self) -> str:
        return " ".join(w.text for w in self.words)

    def rewrites_per_100(self) -> float:
        return 100.0 * self.erased_words / len(self.words) if self.words else 0.0


class CaptionEngine:
    """Feed audio blocks in, get caption updates out. See SPEC.md section 3 for the rules."""

    def __init__(
        self,
        asr: AsrBackend,
        vad: VadModel,
        config: EngineConfig | None = None,
        clock: Clock | None = None,
        language: str = "auto",
    ) -> None:
        self.asr = asr
        self.config = config or EngineConfig()
        self.clock: Clock = clock if clock is not None else VirtualClock()
        if language != "auto" and language not in self.config.languages:
            raise ValueError(f"language must be 'auto' or one of {self.config.languages}, not {language!r}")
        self.language_mode = language
        self.gate = UtteranceGate(vad, self.config.vad, self.config.sample_rate)
        self.stabilizer = LocalAgreement(n=self.config.agreement)
        self.transcript = Transcript()
        self.decodes: list[DecodeRecord] = []
        self.utterances: list[UtteranceRecord] = []
        self.compute_s = 0.0
        self._chunks: list[np.ndarray] = []
        self._buffer_samples = 0
        self._offset = 0.0
        self._new_samples = 0
        self._utterance: UtteranceRecord | None = None
        self._language: str | None = None
        self._language_locked = False
        self._partial: tuple[Word, ...] = ()
        self._seq = 0

    def feed(self, samples: np.ndarray) -> list[CaptionUpdate]:
        events = self.gate.push(samples)
        self._charge(self.gate.last_compute_s)
        updates: list[CaptionUpdate] = []
        for event in events:
            if isinstance(event, GateStart):
                self._start(event)
            elif isinstance(event, GateAudio):
                self._append(event.samples)
            elif isinstance(event, GateEnd):
                updates += self._end(event)
        min_chunk = self.config.min_chunk_s * self.config.sample_rate
        if self._utterance is not None and self._new_samples >= min_chunk - 0.5:
            updates += self._decode(final=False)
        return updates

    def finish(self) -> list[CaptionUpdate]:
        updates: list[CaptionUpdate] = []
        for event in self.gate.flush():
            if isinstance(event, GateEnd):
                updates += self._end(event)
        return updates

    @property
    def buffer_s(self) -> float:
        return self._buffer_samples / self.config.sample_rate

    def _start(self, event: GateStart) -> None:
        self._utterance = UtteranceRecord(index=-1, start=event.time)
        self._chunks = [event.audio]
        self._buffer_samples = len(event.audio)
        self._offset = event.time
        self._new_samples = len(event.audio)
        fixed = self.language_mode != "auto"
        self._language = self.language_mode if fixed else None
        self._language_locked = fixed
        self.stabilizer.reset()

    def _append(self, samples: np.ndarray) -> None:
        if self._utterance is None or len(samples) == 0:
            return
        self._chunks.append(samples)
        self._buffer_samples += len(samples)
        self._new_samples += len(samples)

    def _end(self, event: GateEnd) -> list[CaptionUpdate]:
        utterance = self._utterance
        if utterance is None:
            return []
        if utterance.index < 0 and event.speech_s < self.config.vad.min_speech_s:
            self._utterance = None
            self._chunks, self._buffer_samples = [], 0
            return []
        keep = round((event.time - self._offset) * self.config.sample_rate)
        audio = self._audio()
        if 0 < keep < len(audio):
            self._chunks, self._buffer_samples = [audio[:keep]], keep
        updates = self._decode(final=True)
        utterance.end = event.time
        self._utterance = None
        self._chunks, self._buffer_samples = [], 0
        self.stabilizer.reset()
        return updates

    def _decode(self, final: bool) -> list[CaptionUpdate]:
        utterance = self._utterance
        assert utterance is not None
        cfg = self.config
        audio = self._audio()
        duration = len(audio) / cfg.sample_rate
        at = self.clock.now()
        compute = 0.0
        if not self._language_locked:
            started = time.perf_counter()
            guess = self.asr.detect_language(audio, offset=self._offset, allowed=cfg.languages)
            cost = guess.compute_s if guess.compute_s is not None else time.perf_counter() - started
            self._charge(cost)
            compute += cost
            self._language = guess.language
            if duration >= cfg.lang_lock_s or final:
                self._language_locked = True
        language = self._language or cfg.languages[0]
        prompt = self._prompt(language)
        started = time.perf_counter()
        result = self.asr.transcribe(audio, offset=self._offset, language=language, prompt=prompt)
        cost = result.compute_s if result.compute_s is not None else time.perf_counter() - started
        self._charge(cost)
        compute += cost
        now = self.clock.now()
        self.decodes.append(DecodeRecord(at, self._offset, duration, language, prompt, final, compute))
        if utterance.index < 0:
            utterance.index = len(self.utterances)
            self.utterances.append(utterance)
        utterance.language = language
        self._new_samples = 0

        if final:
            committed = self.stabilizer.finalize(result.words, at=now)
            partial: list[Pending] = []
        else:
            committed, partial = self.stabilizer.update(result.words, at=now)
            forced = self._trim()
            if forced:
                committed = committed + forced
                partial = self.stabilizer.tail
        words = [
            CommittedWord(
                p.word.text,
                p.word.start,
                p.word.end,
                shown_at=p.shown_at,
                committed_at=now,
                language=language,
                utterance=utterance.index,
            )
            for p in committed
        ]
        return self._emit(now, words, tuple(p.word for p in partial), language, final)

    def _trim(self) -> list[Pending]:
        """Cut a long buffer at a committed sentence end, or at any committed word past the hard limit."""
        cfg = self.config
        if self.buffer_s <= cfg.trim_s:
            return []
        forced: list[Pending] = []
        inside = self.stabilizer.committed_in_buffer
        cut = next((w.end for w in reversed(inside) if w.text.rstrip().endswith(SENTENCE_END)), None)
        if cut is None and self.buffer_s > cfg.max_buffer_s:
            if not inside:
                forced = self.stabilizer.force_commit(keep_last=2)
            inside = self.stabilizer.committed_in_buffer
            cut = inside[-1].end if inside else None
        if cut is not None and cut > self._offset:
            drop = min(round((cut - self._offset) * cfg.sample_rate), self._buffer_samples)
            audio = self._audio()[drop:]
            self._chunks, self._buffer_samples = [audio], len(audio)
            self._offset += drop / cfg.sample_rate
            self.stabilizer.forget_before(self._offset)
        return forced

    def _prompt(self, language: str) -> str:
        """The last committed text in this language that is no longer in the buffer."""
        limit = self.config.prompt_chars
        if limit <= 0:
            return ""
        parts: list[str] = []
        size = 0
        for w in reversed(self.transcript.words[-2000:]):
            if w.end > self._offset + 1e-9 or w.language != language:
                continue
            if size + len(w.text) + 1 > limit and parts:
                break
            parts.append(w.text)
            size += len(w.text) + 1
        return " ".join(reversed(parts))

    def _emit(
        self, now: float, committed: list[CommittedWord], partial: tuple[Word, ...], language: str, final: bool
    ) -> list[CaptionUpdate]:
        same_partial = [w.text for w in partial] == [w.text for w in self._partial]
        if not committed and not final and same_partial:
            return []
        self._seq += 1
        update = CaptionUpdate(self._seq, now, tuple(committed), partial, language, final)
        self._partial = partial
        self.transcript.apply(update)
        return [update]

    def _audio(self) -> np.ndarray:
        if not self._chunks:
            return np.zeros(0, dtype=np.float32)
        if len(self._chunks) > 1:
            self._chunks = [np.concatenate(self._chunks)]
        return self._chunks[0]

    def _charge(self, seconds: float) -> None:
        self.compute_s += seconds
        self.clock.charge(seconds)
