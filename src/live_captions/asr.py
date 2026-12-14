"""Speech recognition with faster-whisper (CTranslate2, int8 on CPU) and the hallucination filter."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

import numpy as np

from live_captions.text import normalize
from live_captions.types import SAMPLE_RATE, AsrResult, LanguageGuess, Word

# Systran's CTranslate2 conversions (MIT), pinned so every run uses the same weights.
MODELS: dict[str, tuple[str, str]] = {
    "tiny": ("Systran/faster-whisper-tiny", "d90ca5fe260221311c53c58e660288d3deb8d356"),
    "base": ("Systran/faster-whisper-base", "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66"),
    "small": ("Systran/faster-whisper-small", "536b0662742c02347bc0e980a01041f333bce120"),
    "medium": ("Systran/faster-whisper-medium", "08e178d48790749d25932bbc082711ddcfdfbc4f"),
    "large-v3-turbo": ("dropbox-dash/faster-whisper-large-v3-turbo", "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf"),
}

# Subtitle credit lines that Whisper writes over silence or noise. They are never speech at a meetup.
_HALLUCINATIONS = [
    re.compile(r"^napisy (stworzone|wykonane|przygotowane|zrobione) przez społeczność amara org$"),
    re.compile(r"^(subtitles|captions) by the amara org community$"),
]


# Whole segments that Whisper produces on silence or noise, picked up from video subtitles in its training data.
# Only exact matches of the full segment are dropped, so the same words inside real speech stay.
_SILENCE_LINES = {"subscribe", "please subscribe", "thanks for watching", "thank you for watching"}

# Above this gzip compression ratio a segment is repetitive (faster-whisper's own threshold for re-decoding).
MAX_COMPRESSION_RATIO = 2.4

# Token budget per decode: generous for fast speech (Polish runs near 6 tokens a second), but it stops a
# repetition loop from running to Whisper's 448-token limit.
TOKENS_PER_S = 10
MAX_TOKENS = 300


def is_hallucination(text: str) -> bool:
    """True for a known credit line or silence phrase that Whisper produces without speech."""
    normalized = normalize(text)
    return normalized in _SILENCE_LINES or any(p.match(normalized) for p in _HALLUCINATIONS)


def decode_options(seconds: float, language: str, prompt: str, *, beam_size: int = 1) -> dict:
    """faster-whisper settings for one decode of a buffer `seconds` long."""
    return {
        "language": language,
        "beam_size": beam_size,
        "best_of": 1,
        # Greedy at temperature 0. Only a repetitive result is decoded again, once, at a higher temperature: a low
        # average log-probability is normal for a buffer cut mid-word and would trigger re-decoding on most calls,
        # and a longer chain of retries turned one looping buffer into a 20-second backlog in the evaluation.
        "temperature": (0.0, 0.5),
        "compression_ratio_threshold": MAX_COMPRESSION_RATIO,
        "log_prob_threshold": None,
        "no_speech_threshold": 0.6,
        "max_new_tokens": min(MAX_TOKENS, int(20 + TOKENS_PER_S * seconds)),
        "word_timestamps": True,
        # Each decode sees the whole buffer; earlier text would carry over twice.
        "condition_on_previous_text": False,
        "initial_prompt": prompt or None,
        # The engine's own VAD has already removed silence between utterances.
        "vad_filter": False,
    }


def cut_repetition(words: Sequence[Word]) -> list[Word]:
    """Cut a hypothesis where it starts looping: at an immediate repeat of a phrase of three or more words, or at
    the third consecutive copy of a one- or two-word phrase ("bardzo bardzo" is real Polish; three times is not).
    Repetition loops can stay under the compression-ratio check when they start late in a long buffer."""
    keys = [normalize(w.text) for w in words]
    for i in range(len(keys)):
        for n in range(1, 7):
            copies = 2 if n >= 3 else 3
            if i + copies * n > len(keys):
                break
            if all(keys[i + k * n : i + (k + 1) * n] == keys[i : i + n] for k in range(1, copies)):
                return list(words[: i + n])
    return list(words)


def in_latin_script(text: str) -> bool:
    """True if every letter is Latin (Polish letters included). Polish and English captions need nothing else, and
    a word in another script is a sign of a broken decode."""
    return all(unicodedata.name(ch, "").startswith("LATIN") for ch in text if ch.isalpha())


def model_in_cache(model: str) -> bool:
    """Whether the pinned model files are already in the local Hugging Face cache (no network)."""
    from huggingface_hub import try_to_load_from_cache

    repo, revision = MODELS[model]

    def cached(name: str) -> bool:
        return isinstance(try_to_load_from_cache(repo, name, revision=revision), str)

    # large-v3-turbo ships its vocabulary as JSON, the older conversions as text
    return all(cached(n) for n in ("model.bin", "config.json", "tokenizer.json")) and (
        cached("vocabulary.txt") or cached("vocabulary.json")
    )


def download_model(model: str) -> str:
    from huggingface_hub import snapshot_download

    repo, revision = MODELS[model]
    return snapshot_download(repo, revision=revision)


class FasterWhisperAsr:
    """Whisper through faster-whisper: greedy decoding with temperature fallback, word timestamps, and no VAD of
    its own (the engine gates)."""

    def __init__(
        self,
        model: str = "tiny",
        *,
        compute_type: str = "int8",
        cpu_threads: int = 4,
        beam_size: int = 1,
        local_files_only: bool = False,
    ) -> None:
        from faster_whisper import WhisperModel

        repo, revision = MODELS[model]
        self.name = f"faster-whisper-{model}"
        self.beam_size = beam_size
        self.model = WhisperModel(
            repo,
            device="cpu",
            compute_type=compute_type,
            cpu_threads=cpu_threads,
            revision=revision,
            local_files_only=local_files_only,
        )

    def transcribe(self, audio: np.ndarray, *, offset: float, language: str, prompt: str) -> AsrResult:
        segments, info = self.model.transcribe(
            np.asarray(audio, dtype=np.float32),
            **decode_options(len(audio) / SAMPLE_RATE, language, prompt, beam_size=self.beam_size),
        )
        words: list[Word] = []
        for segment in segments:
            if segment.compression_ratio > MAX_COMPRESSION_RATIO or is_hallucination(segment.text):
                continue
            for w in segment.words or []:
                text = w.word.strip()
                if text and in_latin_script(text):
                    words.append(Word(text, offset + w.start, offset + w.end, w.probability))
        return AsrResult(words=cut_repetition(words), language=info.language)

    def detect_language(self, audio: np.ndarray, *, offset: float, allowed: Sequence[str]) -> LanguageGuess:
        _, _, all_probs = self.model.detect_language(np.asarray(audio, dtype=np.float32))
        probs = dict.fromkeys(allowed, 0.0)
        for lang, p in all_probs:
            if lang in probs:
                probs[lang] = float(p)
        best = max(allowed, key=lambda lang: probs[lang])
        return LanguageGuess(best, probs)
