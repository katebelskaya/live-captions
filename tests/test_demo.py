"""A13: the demo runs offline, end to end, through a real server and WebSocket client."""

from __future__ import annotations

from live_captions.demo import run_demo
from live_captions.text import normalize


def test_demo_runs_end_to_end(tmp_path):
    result = run_demo(out_dir=tmp_path)
    assert normalize(result.text) == normalize(result.expected_text)
    assert result.ws_messages > 5
    assert normalize(result.ws_text) == normalize(result.expected_text)
    assert result.languages == ["en", "pl", "en", "pl"]
    srt = (tmp_path / "demo.srt").read_text(encoding="utf-8")
    vtt = (tmp_path / "demo.vtt").read_text(encoding="utf-8")
    assert srt.count("-->") >= 4
    assert vtt.startswith("WEBVTT")
    assert (tmp_path / "demo.txt").read_text(encoding="utf-8").count("\n") == 4
    assert (tmp_path / "demo_metrics.json").exists()
    assert result.metrics["rewrites_per_100"] > 0
    assert result.metrics["wer"] == 0.0
