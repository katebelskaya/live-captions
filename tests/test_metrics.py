"""A7: the rewrite metric. A8: WER and CER with Polish-safe normalization."""

from __future__ import annotations

import pytest

from live_captions.metrics import cer, erasure, language_accuracy, rewrites_per_100, rtf, wer
from live_captions.text import normalize, word_key


def test_erasure_counts_words_removed_from_the_end_of_the_display():
    displays = [["a"], ["a", "b"], ["a", "c", "d"], ["a", "c", "d", "e"]]
    assert erasure(displays) == 1


def test_erasure_of_a_full_rewrite():
    assert erasure([["x", "y", "z"], ["p"]]) == 3


def test_erasure_is_zero_for_append_only_displays():
    assert erasure([[], ["a"], ["a", "b"], ["a", "b", "c"]]) == 0


def test_rewrites_per_100_words():
    assert rewrites_per_100(erased=1, words=4) == pytest.approx(25.0)
    assert rewrites_per_100(erased=0, words=0) == 0.0


def test_normalize_keeps_polish_letters_and_folds_case():
    assert normalize("Zażółć, GĘŚLĄ jaźń!") == "zażółć gęślą jaźń"


def test_normalize_drops_punctuation_and_splits_hyphens():
    assert normalize("  One-hundred   percent… (really)? ") == "one hundred percent really"
    assert normalize("Ala ma kota.") == normalize("ala ma kota")


def test_word_key_ignores_case_and_punctuation():
    assert word_key("Hello,") == word_key("hello") == "hello"
    assert word_key("„Łódź”") == "łódź"


def test_wer_and_cer_on_known_pairs():
    assert wer(["ala ma kota"], ["Ala ma psa."]) == pytest.approx(1 / 3)
    assert cer(["abc"], ["abd"]) == pytest.approx(1 / 3)
    assert wer(["one two", "three four"], ["one two", "three"]) == pytest.approx(1 / 4)


def test_wer_of_identical_text_is_zero():
    assert wer(["Dzień dobry, witamy."], ["dzień dobry witamy"]) == 0.0


def test_rtf():
    assert rtf(compute_s=30.0, audio_s=120.0) == pytest.approx(0.25)


def test_language_accuracy_matches_by_overlap():
    references = [(0.0, 5.0, "en"), (6.0, 11.0, "pl"), (12.0, 17.0, "en")]
    utterances = [(0.2, 5.1, "en"), (6.1, 9.0, "pl"), (9.2, 10.9, "en"), (12.3, 16.8, "en")]
    assert language_accuracy(utterances, references) == pytest.approx(3 / 4)
