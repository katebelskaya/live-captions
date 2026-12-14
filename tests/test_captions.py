"""A9: caption layout and SRT/VTT export."""

from __future__ import annotations

import re
from itertools import pairwise

import pytest

from live_captions.captions import (
    Cue,
    CueRules,
    build_cues,
    format_timestamp,
    to_srt,
    to_vtt,
    transcript_text,
    wrap,
)
from tests.helpers import w

SRT_TIME = r"\d{2}:\d{2}:\d{2},\d{3}"
VTT_TIME = r"\d{2}:\d{2}:\d{2}\.\d{3}"


def test_wrap_respects_the_line_length():
    text = "Napisy na żywo pomagają osobom głuchym i słabosłyszącym śledzić wystąpienia na spotkaniach."
    lines = wrap(text, 42)
    assert all(len(line) <= 42 for line in lines)
    assert " ".join(lines) == text


def test_wrap_splits_a_word_longer_than_a_line():
    lines = wrap("a " + "x" * 50, 20)
    assert all(len(line) <= 20 for line in lines)
    assert "".join(lines).replace(" ", "") == "a" + "x" * 50


def test_format_timestamp():
    assert format_timestamp(3725.5) == "01:02:05,500"
    assert format_timestamp(0.0004, sep=".") == "00:00:00.000"


def _words(text: str, start: float = 0.0, step: float = 0.4, dur: float = 0.3):
    out = []
    for i, token in enumerate(text.split()):
        out.append(w(token, start + i * step, start + i * step + dur))
    return out


def test_cues_split_after_sentence_ends():
    cues = build_cues(_words("Hello everyone. Welcome to the meetup."))
    assert [" ".join(c.lines) for c in cues] == ["Hello everyone.", "Welcome to the meetup."]


def test_cues_split_at_pauses():
    words = _words("we start now") + _words("after a break", start=3.0)
    cues = build_cues(words)
    assert [" ".join(c.lines) for c in cues] == ["we start now", "after a break"]


def test_cues_never_need_a_third_line_and_lines_fit():
    text = " ".join(["słowo"] * 60)
    cues = build_cues(_words(text, step=0.25, dur=0.2), CueRules(max_chars=42))
    assert all(1 <= len(c.lines) <= 2 for c in cues)
    assert all(len(line) <= 42 for c in cues for line in c.lines)
    assert all(c.end - c.start <= 6.0 + 1e-9 for c in cues)


def test_cues_are_ordered_and_do_not_overlap_and_last_long_enough():
    words = _words("Yes.", start=0.0, dur=0.2) + _words("No.", start=0.5, dur=0.2) + _words("Maybe.", start=5.0)
    cues = build_cues(words)
    for a, b in pairwise(cues):
        assert a.end <= b.start
    assert cues[0].end == pytest.approx(cues[1].start)  # extended up to the next cue
    assert cues[-1].end - cues[-1].start >= 1.0


def test_srt_format():
    cues = [Cue(0.0, 1.5, ("Hello everyone.",)), Cue(2.0, 3.25, ("Welcome", "to the meetup."))]
    srt = to_srt(cues)
    blocks = srt.strip().split("\n\n")
    assert len(blocks) == 2
    for i, block in enumerate(blocks, start=1):
        lines = block.split("\n")
        assert lines[0] == str(i)
        assert re.fullmatch(f"{SRT_TIME} --> {SRT_TIME}", lines[1])
    assert "00:00:02,000 --> 00:00:03,250\nWelcome\nto the meetup." in srt


def test_vtt_format():
    vtt = to_vtt([Cue(0.0, 1.5, ("Cześć!",))])
    assert vtt.startswith("WEBVTT\n\n")
    assert re.search(f"{VTT_TIME} --> {VTT_TIME}\nCześć!", vtt)


def test_transcript_text_puts_each_utterance_on_its_own_line():
    class CW:
        def __init__(self, text, utterance):
            self.text, self.utterance = text, utterance

    words = [CW("Hello", 0), CW("there.", 0), CW("Dzień", 1), CW("dobry.", 1)]
    assert transcript_text(words) == "Hello there.\nDzień dobry.\n"
