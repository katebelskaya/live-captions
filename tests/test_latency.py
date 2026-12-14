"""A6: latency accounting, by hand-computed timelines."""

from __future__ import annotations

import numpy as np
import pytest

from live_captions.clock import VirtualClock
from live_captions.engine import CaptionEngine, EngineConfig
from live_captions.metrics import latency_summary, percentile
from live_captions.scripted import ScriptedAsr, ScriptedVad, ScriptWord
from live_captions.simulate import simulate
from live_captions.types import SAMPLE_RATE, CommittedWord
from tests.helpers import probs_for

SCRIPT = [
    ScriptWord("alpha", 0.2, 0.6, "en"),
    ScriptWord("beta", 0.9, 1.3, "en"),
    ScriptWord("gamma", 1.5, 2.3, "en"),
    ScriptWord("delta", 2.5, 2.9, "en"),
]


def run(cost_s: float):
    asr = ScriptedAsr(SCRIPT, partial="drop", cost_s=cost_s)
    vad = ScriptedVad(probs_for([(0.0, 4.0)], 5.0))
    engine = CaptionEngine(asr, vad, EngineConfig(min_chunk_s=1.0, agreement=2), VirtualClock(), "en")
    simulate(np.zeros(5 * SAMPLE_RATE, np.float32), engine, block_s=0.1)
    return {w.text: w for w in engine.transcript.words}, engine


def test_zero_cost_timeline():
    words, _ = run(0.0)
    # Decodes run at 1.0, 2.0 and 3.0 s. "beta" ends at 1.3 s: it is complete in the 2.0 s decode
    # (shown) and agreed by the 3.0 s decode (committed).
    assert words["beta"].shown_at == pytest.approx(2.0)
    assert words["beta"].committed_at == pytest.approx(3.0)
    assert words["alpha"].shown_at == pytest.approx(1.0)
    assert words["alpha"].committed_at == pytest.approx(2.0)


def test_compute_time_is_added():
    words, _ = run(0.4)
    assert words["beta"].shown_at == pytest.approx(2.4)
    assert words["beta"].committed_at == pytest.approx(3.4)


def test_backlog_when_decoding_is_slower_than_the_chunk():
    words, engine = run(1.5)
    # 1.0 s decode ends at 2.5 s; the next one takes the 1.5 s backlog at once and ends at 4.0 s;
    # the one after that ends at 5.5 s.
    assert words["beta"].shown_at == pytest.approx(4.0)
    assert words["beta"].committed_at == pytest.approx(5.5)
    assert engine.compute_s == pytest.approx(1.5 * len(engine.decodes))


def test_latency_summary_uses_word_ends():
    words = [
        CommittedWord("a", 0.0, 1.0, shown_at=1.5, committed_at=2.0, language="en", utterance=0),
        CommittedWord("b", 1.0, 2.0, shown_at=3.0, committed_at=4.0, language="en", utterance=0),
    ]
    summary = latency_summary(words)
    assert summary["partial_p50"] == pytest.approx(0.75)
    assert summary["final_p50"] == pytest.approx(1.5)
    assert summary["final_p95"] == pytest.approx(1.95)


def test_percentile_interpolates():
    assert percentile([1.0, 2.0, 3.0, 4.0], 50) == pytest.approx(2.5)
    assert percentile([], 50) is None
