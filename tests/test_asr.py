"""A15: the hallucination filter, plus the scripted ASR used by tests and the demo."""

from __future__ import annotations

import numpy as np
import pytest

from live_captions.asr import cut_repetition, decode_options, in_latin_script, is_hallucination
from live_captions.scripted import ScriptedAsr, ScriptWord
from live_captions.types import Word


@pytest.mark.parametrize(
    "text",
    [
        "Napisy stworzone przez społeczność Amara.org",
        " napisy wykonane przez społeczność amara.org",
        "Napisy przygotowane przez społeczność Amara.org.",
        "Subtitles by the Amara.org community",
        "Subscribe.",
        "Thanks for watching!",
    ],
)
def test_known_credit_lines_are_dropped(text):
    assert is_hallucination(text)


@pytest.mark.parametrize(
    "text",
    ["Dziękuję bardzo za uwagę.", "Thank you.", "Amara is a name.", "Subtitles are useful for everyone."],
)
def test_real_speech_is_kept(text):
    assert not is_hallucination(text)


@pytest.mark.parametrize("word", ["Zażółć", "gęślą", "JAŹŃ,", "don't", "2026", "35mm", "café"])
def test_latin_words_pass_the_script_filter(word):
    assert in_latin_script(word)


@pytest.mark.parametrize("word", ["詞", "本tskool", "привет", "誘"])
def test_words_in_other_scripts_are_dropped(word):
    assert not in_latin_script(word)


def test_decode_options_guard_against_runaway_output():
    options = decode_options(10.0, "pl", "")
    assert options["temperature"] == (0.0, 0.5)
    assert options["log_prob_threshold"] is None
    assert options["max_new_tokens"] == 120
    assert options["initial_prompt"] is None
    assert options["word_timestamps"] is True
    assert decode_options(40.0, "en", "earlier text")["max_new_tokens"] == 300


def _words(text: str):
    return [Word(t, i * 0.3, i * 0.3 + 0.2) for i, t in enumerate(text.split())]


def test_a_looping_hypothesis_is_cut_after_one_copy():
    words = _words("Wydaje się, że to nie są, że to nie są, że to nie sąszą")
    assert [w.text for w in cut_repetition(words)] == ["Wydaje", "się,", "że", "to", "nie", "są,"]


def test_short_repeats_are_cut_at_the_third_copy():
    assert [w.text for w in cut_repetition(_words("dogs are dogs are dogs are fun"))] == ["dogs", "are"]
    assert [w.text for w in cut_repetition(_words("no no no no"))] == ["no"]


@pytest.mark.parametrize(
    "text",
    ["To jest bardzo bardzo ważne.", "We will, we will rock you", "Ala ma kota, a kot ma Alę.", "one two three"],
)
def test_ordinary_speech_is_left_alone(text):
    words = _words(text)
    assert cut_repetition(words) == words


SCRIPT = [ScriptWord("hello", 0.0, 0.5, "en"), ScriptWord("everyone", 0.6, 1.4, "en")]


def test_scripted_asr_returns_complete_words_with_offsets():
    asr = ScriptedAsr(SCRIPT, partial="drop")
    result = asr.transcribe(np.zeros(16000, np.float32), offset=0.0, language="en", prompt="")
    assert [w.text for w in result.words] == ["hello"]


def test_scripted_asr_truncates_a_word_cut_by_the_buffer_end():
    asr = ScriptedAsr(SCRIPT, partial="truncate")
    result = asr.transcribe(np.zeros(int(1.1 * 16000), np.float32), offset=0.0, language="en", prompt="")
    assert [w.text for w in result.words] == ["hello", "every"]
    assert result.words[-1].end == pytest.approx(1.1)


def test_scripted_asr_reports_its_simulated_cost():
    asr = ScriptedAsr(SCRIPT, cost_s=0.1, cost_per_audio_s=0.05)
    result = asr.transcribe(np.zeros(32000, np.float32), offset=0.0, language="en", prompt="")
    assert result.compute_s == pytest.approx(0.2)


def test_scripted_language_detection_follows_the_words():
    script = [ScriptWord("dzień", 0.0, 0.5, "pl"), ScriptWord("dobry", 0.6, 1.0, "pl")]
    guess = ScriptedAsr(script).detect_language(np.zeros(16000, np.float32), offset=0.0, allowed=("pl", "en"))
    assert guess.language == "pl"
    assert guess.probabilities["pl"] > guess.probabilities["en"]
