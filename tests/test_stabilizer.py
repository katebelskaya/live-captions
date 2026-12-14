"""A4: LocalAgreement commits only what consecutive hypotheses agree on, and never takes it back."""

from __future__ import annotations

import pytest

from live_captions.stabilizer import LocalAgreement
from tests.helpers import w


def texts(items):
    return [p.word.text for p in items]


def test_single_hypothesis_commits_nothing():
    la = LocalAgreement(n=2)
    committed, tail = la.update([w("ala", 0.1, 0.4), w("ma", 0.5, 0.7)], at=1.0)
    assert committed == []
    assert texts(tail) == ["ala", "ma"]


def test_la2_commits_the_common_prefix_only():
    la = LocalAgreement(n=2)
    la.update([w("ala", 0.1, 0.4), w("ma", 0.5, 0.7), w("ko", 0.8, 1.0)], at=1.0)
    committed, tail = la.update([w("ala", 0.1, 0.4), w("ma", 0.5, 0.7), w("kota", 0.8, 1.2), w("i", 1.3, 1.4)], at=2.0)
    assert texts(committed) == ["ala", "ma"]
    assert texts(tail) == ["kota", "i"]


def test_comparison_ignores_case_and_punctuation_and_keeps_the_newest_form():
    la = LocalAgreement(n=2)
    la.update([w("hello", 0.1, 0.4), w("there", 0.5, 0.8)], at=1.0)
    committed, _ = la.update([w("Hello,", 0.1, 0.4), w("there.", 0.5, 0.8)], at=2.0)
    assert texts(committed) == ["Hello,", "there."]


def test_committed_words_are_never_repeated_or_changed():
    la = LocalAgreement(n=2)
    hyps = [
        [w("a", 0.0, 0.2)],
        [w("a", 0.0, 0.2), w("b", 0.3, 0.5)],
        [w("a", 0.0, 0.2), w("b", 0.3, 0.5), w("c", 0.6, 0.8)],
        [w("A", 0.0, 0.2), w("b", 0.3, 0.5), w("c", 0.6, 0.8), w("d", 0.9, 1.1)],
        [w("x", 0.0, 0.2), w("y", 0.3, 0.5), w("c", 0.6, 0.8), w("d", 0.9, 1.1), w("e", 1.2, 1.3)],
    ]
    out = []
    for k, hyp in enumerate(hyps):
        committed, _ = la.update(hyp, at=float(k + 1))
        out += texts(committed)
    assert out == ["a", "b", "c", "d"]


def test_overlap_with_committed_words_is_removed_when_timestamps_drift():
    la = LocalAgreement(n=2)
    la.update([w("we", 0.0, 0.2), w("are", 0.3, 0.5), w("going", 0.6, 0.9), w("to", 1.0, 1.2)], at=1.0)
    committed, _ = la.update(
        [w("we", 0.0, 0.2), w("are", 0.3, 0.5), w("going", 0.6, 0.9), w("to", 1.0, 1.2), w("the", 1.3, 1.5)],
        at=2.0,
    )
    assert texts(committed) == ["we", "are", "going", "to"]
    # The next decode places "to" later than before (timestamp drift); it must not come back.
    committed, tail = la.update([w("to", 1.15, 1.3), w("the", 1.35, 1.5), w("park", 1.6, 2.0)], at=3.0)
    assert texts(committed) == ["the"]
    assert texts(tail) == ["park"]


def test_la3_waits_for_three_agreeing_hypotheses():
    la = LocalAgreement(n=3)
    hyp = [w("raz", 0.0, 0.3), w("dwa", 0.4, 0.7)]
    assert la.update(hyp, at=1.0)[0] == []
    assert la.update(hyp, at=2.0)[0] == []
    committed, _ = la.update([*hyp, w("trzy", 0.8, 1.1)], at=3.0)
    assert texts(committed) == ["raz", "dwa"]


def test_shown_time_survives_a_shift_in_the_tail():
    la = LocalAgreement(n=2)
    la.update([w("a", 0.1, 0.2), w("b", 0.3, 0.4)], at=1.0)
    la.update([w("x", 0.0, 0.05), w("a", 0.1, 0.2), w("b", 0.3, 0.4)], at=2.0)
    committed, _ = la.update([w("x", 0.0, 0.05), w("a", 0.1, 0.2), w("b", 0.3, 0.4), w("c", 0.5, 0.6)], at=3.0)
    assert texts(committed) == ["x", "a", "b"]
    assert [p.shown_at for p in committed] == pytest.approx([2.0, 1.0, 1.0])


def test_a_changed_word_gets_a_new_shown_time():
    la = LocalAgreement(n=2)
    la.update([w("kot", 0.1, 0.4)], at=1.0)
    la.update([w("kota", 0.1, 0.5)], at=2.0)
    committed, _ = la.update([w("kota", 0.1, 0.5), w("ma", 0.6, 0.8)], at=3.0)
    assert texts(committed) == ["kota"]
    assert committed[0].shown_at == pytest.approx(2.0)


def test_finalize_commits_the_final_hypothesis():
    la = LocalAgreement(n=2)
    la.update([w("a", 0.0, 0.2), w("b", 0.3, 0.5)], at=1.0)
    la.update([w("a", 0.0, 0.2), w("b", 0.3, 0.5), w("c", 0.6, 0.8)], at=2.0)
    final = la.finalize([w("a", 0.0, 0.2), w("b", 0.3, 0.5), w("c", 0.6, 0.8), w("d", 0.9, 1.0)], at=3.0)
    assert texts(final) == ["c", "d"]
    assert final[0].shown_at == pytest.approx(2.0)
    assert final[1].shown_at == pytest.approx(3.0)


def test_finalize_without_a_hypothesis_commits_the_current_tail():
    la = LocalAgreement(n=2)
    la.update([w("a", 0.0, 0.2), w("b", 0.3, 0.5)], at=1.0)
    assert texts(la.finalize(None, at=1.5)) == ["a", "b"]


def test_reset_starts_a_new_utterance():
    la = LocalAgreement(n=2)
    la.update([w("a", 0.0, 0.2)], at=1.0)
    la.update([w("a", 0.0, 0.2)], at=2.0)
    la.reset()
    assert la.last_committed_end is None
    assert la.update([w("a", 5.0, 5.2)], at=6.0)[0] == []


def test_forget_before_drops_words_from_the_overlap_window():
    la = LocalAgreement(n=2)
    la.update([w("a", 0.0, 0.2), w("b", 0.3, 0.5)], at=1.0)
    la.update([w("a", 0.0, 0.2), w("b", 0.3, 0.5)], at=2.0)
    la.forget_before(0.25)
    assert [x.text for x in la.committed_in_buffer] == ["b"]
