"""A2: the utterance gate on scripted probabilities. A3: Silero streaming equals the batch call."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from live_captions.scripted import ScriptedVad
from live_captions.sources import load_audio
from live_captions.types import SAMPLE_RATE
from live_captions.vad import EnergyVad, GateAudio, GateEnd, GateStart, SileroVad, UtteranceGate, VadConfig
from tests.helpers import FIXTURES, FRAME, FRAME_S, tone


def run_gate(probs, cfg=None, block=1600):
    gate = UtteranceGate(ScriptedVad(probs), cfg or VadConfig())
    audio = np.zeros(len(probs) * FRAME, np.float32)
    events = []
    for i in range(0, len(audio), block):
        events += gate.push(audio[i : i + block])
    return gate, events


def only(events, kind):
    return [e for e in events if isinstance(e, kind)]


def test_start_has_preroll_and_end_waits_for_min_silence():
    probs = [0.0] * 10 + [0.9] * 20 + [0.0] * 30
    _, events = run_gate(probs)
    starts, ends = only(events, GateStart), only(events, GateEnd)
    assert len(starts) == 1
    assert len(ends) == 1
    assert starts[0].time == pytest.approx(10 * FRAME_S - 0.2)
    assert len(starts[0].audio) == round(0.2 * SAMPLE_RATE) + FRAME
    assert ends[0].time == pytest.approx(30 * FRAME_S + 0.2)
    assert ends[0].speech_s == pytest.approx(20 * FRAME_S)


def test_no_end_before_min_silence_but_flush_closes_the_utterance():
    probs = [0.0] * 10 + [0.9] * 20 + [0.0] * 15  # 0.48 s of silence: not enough
    gate, events = run_gate(probs)
    assert not only(events, GateEnd)
    tail = gate.flush()
    assert isinstance(tail[-1], GateEnd)


def test_hysteresis_band_does_not_start_speech():
    _, events = run_gate([0.4] * 20 + [0.0] * 5)
    assert not only(events, GateStart)


def test_hysteresis_band_does_not_reset_silence():
    probs = [0.0] * 5 + [0.9] * 20 + [0.0] * 5 + [0.4] * 10 + [0.0] * 20
    _, events = run_gate(probs)
    (end,) = only(events, GateEnd)
    assert end.time == pytest.approx(25 * FRAME_S + 0.2)


def test_speech_frame_resets_silence():
    probs = [0.9] * 20 + [0.0] * 10 + [0.9] + [0.0] * 20
    _, events = run_gate(probs)
    (end,) = only(events, GateEnd)
    assert end.time == pytest.approx(31 * FRAME_S + 0.2)


def test_preroll_is_shorter_at_the_start_of_the_stream():
    _, events = run_gate([0.9] * 10)
    (start,) = only(events, GateStart)
    assert start.time == pytest.approx(0.0)
    assert len(start.audio) == FRAME


def test_speech_audio_is_forwarded_sample_exact():
    gate = UtteranceGate(ScriptedVad([0.9] * 40), VadConfig())
    received = 0
    for i in range(12):
        events = gate.push(np.zeros(1600, np.float32))
        received += sum(len(e.audio) if isinstance(e, GateStart) else 0 for e in events)
        received += sum(len(e.samples) for e in only(events, GateAudio))
        assert received == (i + 1) * 1600


def test_short_blip_reports_its_speech_duration():
    _, events = run_gate([0.0] * 10 + [0.9] * 3 + [0.0] * 20)
    (end,) = only(events, GateEnd)
    assert end.speech_s == pytest.approx(3 * FRAME_S)


def test_vad_state_is_cleared_at_each_utterance_end():
    vad = ScriptedVad([0.0] * 5 + [0.9] * 20 + [0.0] * 20 + [0.9] * 20 + [0.0] * 20)
    gate = UtteranceGate(vad, VadConfig())
    for _ in range(0, 85 * FRAME, 1600):
        gate.push(np.zeros(1600, np.float32))
    assert vad.resets == 2


def test_vad_state_is_cleared_after_long_silence():
    frames = int(12.0 / FRAME_S)
    vad = ScriptedVad([0.0] * frames)
    gate = UtteranceGate(vad, VadConfig(reset_after_silence_s=5.0))
    gate.push(np.zeros(frames * FRAME, np.float32))
    assert vad.resets == 2  # at 5 s and at 10 s


def test_energy_vad_separates_tone_from_quiet():
    rng = np.random.default_rng(0)
    quiet = (rng.standard_normal(SAMPLE_RATE) * 1e-4).astype(np.float32)
    audio = np.concatenate([quiet, tone(1.0, level=0.25), quiet])
    frames = audio[: len(audio) // FRAME * FRAME].reshape(-1, FRAME)
    probs = EnergyVad().probabilities(frames)
    per_s = int(1 / FRAME_S)
    assert probs[: per_s - 1].max() < 0.35
    assert probs[per_s + 1 : 2 * per_s - 1].min() > 0.5


def _speech() -> np.ndarray:
    return load_audio(FIXTURES / "en.wav")


def _noise() -> np.ndarray:
    return (np.random.default_rng(1).standard_normal(3 * SAMPLE_RATE) * 0.05).astype(np.float32)


@pytest.mark.parametrize("make_audio", [_speech, _noise], ids=["speech", "noise"])
def test_silero_streaming_matches_the_batch_call(make_audio):
    audio = make_audio()
    audio = audio[: len(audio) // FRAME * FRAME]
    reference = SileroVad.batch_reference(audio)
    vad = SileroVad()
    frames = audio.reshape(-1, FRAME)
    out, i = [], 0
    for k in itertools.cycle([1, 3, 7, 2]):
        if i >= len(frames):
            break
        out.append(vad.probabilities(frames[i : i + k]))
        i += k
    assert np.allclose(np.concatenate(out), reference, atol=1e-4)


def test_silero_reset_starts_a_fresh_stream():
    audio = _speech()
    frames = audio[: 50 * FRAME].reshape(-1, FRAME)
    vad = SileroVad()
    a = vad.probabilities(frames)
    vad.reset()
    b = vad.probabilities(frames)
    assert np.allclose(a, b)


def test_silero_hears_speech_and_not_silence():
    vad = SileroVad()
    speech = _speech()
    assert vad.probabilities(speech[: len(speech) // FRAME * FRAME].reshape(-1, FRAME)).max() > 0.9
    vad.reset()
    assert vad.probabilities(np.zeros((60, FRAME), np.float32)).max() < 0.2
