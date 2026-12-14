"""A5: the streaming engine with a stub ASR and scripted VAD probabilities."""

from __future__ import annotations

import numpy as np
import pytest

from live_captions.clock import VirtualClock
from live_captions.engine import CaptionEngine, EngineConfig
from live_captions.scripted import ScriptedAsr, ScriptedVad, ScriptWord, speech_regions, timed_script
from live_captions.simulate import simulate
from live_captions.types import SAMPLE_RATE
from tests.helpers import probs_for


def run(
    script, *, language="auto", partial="drop", cost_s=0.0, cost_per_audio_s=0.0, config=None, regions=None, tail_s=1.5
):
    regions = regions if regions is not None else speech_regions(script)
    total_s = (max(end for _, end in regions) if regions else 1.0) + tail_s
    asr = ScriptedAsr(script, partial=partial, cost_s=cost_s, cost_per_audio_s=cost_per_audio_s)
    vad = ScriptedVad(probs_for(regions, total_s))
    engine = CaptionEngine(asr, vad, config or EngineConfig(), VirtualClock(), language=language)
    simulate(np.zeros(int(total_s * SAMPLE_RATE), np.float32), engine, block_s=0.1)
    return engine, asr


def script_text(script):
    return " ".join(w.text for w in script)


TWO_SENTENCES = [
    ("en", "Good evening and welcome to the meetup."),
    ("en", "Tonight we talk about captions for everyone."),
]


def test_prompt_is_off_by_default():
    script = timed_script([("en", "The talk starts now."), ("en", "Questions come later.")])
    _, asr = run(script, language="en")
    assert {c["prompt"] for c in asr.transcribe_calls} == {""}


def test_final_text_equals_the_script():
    script = timed_script(TWO_SENTENCES)
    engine, _ = run(script, language="en")
    assert engine.transcript.text() == script_text(script)


def test_noisy_partials_still_give_the_exact_final_text():
    script = timed_script(TWO_SENTENCES)
    engine, _ = run(script, language="en", partial="truncate", cost_s=0.05, cost_per_audio_s=0.03)
    assert engine.transcript.text() == script_text(script)
    assert engine.transcript.erased_words > 0


def test_each_utterance_ends_with_a_final_update_and_every_word_once():
    script = timed_script(TWO_SENTENCES)
    engine, _ = run(script, language="en")
    finals = [u for u in engine.transcript.updates if u.final]
    assert len(finals) == len(engine.utterances) == 2
    assert [w.text for w in engine.transcript.words] == [w.text for w in script]
    end_of_opening = [w for w in engine.transcript.words if w.utterance == 0][-1]
    assert end_of_opening.committed_at >= engine.utterances[0].end


def test_updates_are_ordered():
    engine, _ = run(timed_script(TWO_SENTENCES), language="en", partial="truncate")
    updates = engine.transcript.updates
    assert [u.seq for u in updates] == list(range(1, len(updates) + 1))
    times = [u.time for u in updates]
    assert times == sorted(times)


def test_prompt_carries_earlier_text_of_the_same_language():
    script = timed_script([("en", "The talk starts now."), ("en", "Questions come later.")])
    engine, asr = run(script, language="auto", config=EngineConfig(prompt_chars=200))
    second = [c for c in asr.transcribe_calls if c["offset"] > engine.utterances[0].end]
    assert second
    assert all(c["prompt"] == "The talk starts now." for c in second)


def test_prompt_skips_text_in_another_language():
    script = timed_script([("en", "The talk starts now."), ("pl", "Pytania będą później.")])
    engine, asr = run(script, language="auto", config=EngineConfig(prompt_chars=200))
    second = [c for c in asr.transcribe_calls if c["offset"] > engine.utterances[0].end]
    assert second
    assert all(c["prompt"] == "" for c in second)


def _long_utterance(sentences: int, punctuate: bool) -> list[ScriptWord]:
    words, t = [], 0.5
    for s in range(sentences):
        for k in range(10):
            text = f"s{s}w{k}" + ("." if punctuate and k == 9 else "")
            words.append(ScriptWord(text, t, t + 0.3, "en"))
            t += 0.4
    return words


def test_long_speech_is_cut_at_sentence_ends():
    script = _long_utterance(10, punctuate=True)
    engine, _ = run(script, language="en", regions=[(0.4, script[-1].end + 0.05)])
    cfg = EngineConfig()
    assert max(d.duration_s for d in engine.decodes) <= cfg.max_buffer_s + cfg.min_chunk_s
    sentence_ends = {round(w.end, 3) for w in script if w.text.endswith(".")}
    cuts = {round(d.offset, 3) for d in engine.decodes if d.offset > 0.5}
    assert cuts
    assert cuts <= sentence_ends
    assert engine.transcript.text() == script_text(script)


def test_long_speech_without_punctuation_is_still_bounded():
    script = _long_utterance(10, punctuate=False)
    engine, _ = run(script, language="en", regions=[(0.4, script[-1].end + 0.05)])
    cfg = EngineConfig()
    assert max(d.duration_s for d in engine.decodes) <= cfg.max_buffer_s + cfg.min_chunk_s
    assert engine.transcript.text() == script_text(script)


def test_auto_language_is_detected_and_locked_per_utterance():
    script = timed_script(
        [("en", "Good evening and welcome to the meetup."), ("pl", "Dzień dobry i witamy na spotkaniu.")]
    )
    engine, asr = run(script, language="auto")
    assert [u.language for u in engine.utterances] == ["en", "pl"]
    cfg = EngineConfig()
    assert asr.detect_calls
    assert all(c["duration_s"] < cfg.lang_lock_s + cfg.min_chunk_s for c in asr.detect_calls)
    for utt in engine.utterances:
        late = [
            c
            for c in asr.transcribe_calls
            if utt.start <= c["offset"] <= utt.end and c["duration_s"] >= cfg.lang_lock_s + 0.5
        ]
        assert late
        assert {c["language"] for c in late} == {utt.language}
    assert [w.language for w in engine.transcript.words] == [w.language for w in script]


def test_fixed_language_never_runs_detection():
    script = timed_script([("pl", "Dzień dobry i witamy na spotkaniu.")])
    engine, asr = run(script, language="pl")
    assert asr.detect_calls == []
    assert {c["language"] for c in asr.transcribe_calls} == {"pl"}
    assert engine.transcript.text() == script_text(script)


def test_short_blip_is_dropped_without_a_decode():
    engine, asr = run([], language="en", regions=[(1.0, 1.1)])
    assert asr.transcribe_calls == []
    assert engine.utterances == []


@pytest.mark.parametrize("n", [2, 3])
def test_agreement_level_is_configurable(n):
    script = timed_script(TWO_SENTENCES)
    engine, _ = run(script, language="en", partial="truncate", config=EngineConfig(agreement=n))
    assert engine.transcript.text() == script_text(script)
