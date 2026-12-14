"""A16: the real pipeline with the tiny faster-whisper model on two FLEURS clips.

Skipped when the model is not in the local Hugging Face cache (`make model` downloads it).
"""

from __future__ import annotations

import json

import pytest

from live_captions.asr import FasterWhisperAsr, model_in_cache
from live_captions.clock import VirtualClock
from live_captions.engine import CaptionEngine, EngineConfig
from live_captions.metrics import wer
from live_captions.simulate import simulate
from live_captions.sources import load_audio
from live_captions.vad import SileroVad
from tests.helpers import FIXTURES

pytestmark = pytest.mark.integration

if not model_in_cache("tiny"):
    pytest.skip("the tiny model is not in the local cache (run `make model`)", allow_module_level=True)

REFERENCES = json.loads((FIXTURES / "fixtures.json").read_text(encoding="utf-8"))
LIMITS = {"en": 0.30, "pl": 0.60}


@pytest.fixture(scope="module")
def asr():
    return FasterWhisperAsr("tiny", local_files_only=True)


def stream(asr, language: str, clip_language: str):
    audio = load_audio(FIXTURES / REFERENCES[clip_language]["file"])
    engine = CaptionEngine(asr, SileroVad(), EngineConfig(), VirtualClock(), language=language)
    simulate(audio, engine, block_s=0.1)
    return engine, audio


@pytest.mark.parametrize("lang", ["en", "pl"])
def test_streaming_wer_is_within_limits_and_close_to_offline(asr, lang):
    engine, audio = stream(asr, lang, lang)
    reference = REFERENCES[lang]["text"]
    streaming = wer([reference], [engine.transcript.text()])
    offline_words = asr.transcribe(audio, offset=0.0, language=lang, prompt="").words
    offline = wer([reference], [" ".join(w.text for w in offline_words)])
    assert streaming <= LIMITS[lang]
    assert streaming <= offline + 0.15
    for word in engine.transcript.words:
        assert word.shown_at <= word.committed_at
        assert word.committed_at >= word.end - 0.5


@pytest.mark.parametrize("lang", ["en", "pl"])
def test_auto_mode_detects_the_spoken_language(asr, lang):
    engine, _ = stream(asr, "auto", lang)
    assert engine.utterances
    assert {u.language for u in engine.utterances} == {lang}
