"""The offline demo: synthetic bilingual audio, the scripted (oracle) ASR, and the real engine, server and page.

Everything except speech recognition is the production path: the energy VAD gates utterances, LocalAgreement
stabilizes the cut-off guesses of the scripted ASR, the hub serves them over a real WebSocket, and the caption
files come back from the HTTP routes. Numbers from this run are labeled "oracle".
"""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from live_captions.clock import RealClock, VirtualClock
from live_captions.engine import CaptionEngine, EngineConfig
from live_captions.metrics import cer, language_accuracy, latency_summary, rtf, wer
from live_captions.scripted import ScriptedAsr, ScriptWord, synthesize, timed_script
from live_captions.server import BackgroundServer, CaptionHub, create_app
from live_captions.simulate import run_live, simulate
from live_captions.sources import ArraySource
from live_captions.types import SAMPLE_RATE, CaptionUpdate
from live_captions.vad import EnergyVad

DEMO_SENTENCES = [
    ("en", "Good evening and welcome to the meetup."),
    ("pl", "Dzień dobry, witamy na spotkaniu."),
    ("en", "Captions appear while people speak, in large and clear letters."),
    ("pl", "Napisy pojawiają się na ekranie, gdy ktoś mówi."),
]


@dataclass
class DemoResult:
    text: str
    expected_text: str
    ws_text: str
    ws_messages: int
    languages: list[str]
    metrics: dict
    files: list[Path] = field(default_factory=list)


def demo_stream(seed: int = 0) -> tuple[np.ndarray, list[ScriptWord]]:
    script = timed_script(DEMO_SENTENCES, start_s=0.8, pause_s=1.4)
    return synthesize(script, script[-1].end + 1.5, seed), script


def demo_engine(script: list[ScriptWord], clock) -> CaptionEngine:
    asr = ScriptedAsr(script, partial="truncate", name="scripted oracle")
    return CaptionEngine(asr, EnergyVad(), EngineConfig(), clock, language="auto")


def oracle_metrics(engine: CaptionEngine, script: list[ScriptWord], audio_s: float) -> dict:
    expected = " ".join(w.text for w in script)
    sentences: list[tuple[float, float, str]] = []
    for w in script:
        if sentences and sentences[-1][2] == w.language and w.start - sentences[-1][1] < 1.0:
            sentences[-1] = (sentences[-1][0], w.end, w.language)
        else:
            sentences.append((w.start, w.end, w.language))
    utterances = [(u.start, u.end or u.start, u.language) for u in engine.utterances]
    return {
        "mode": "oracle",
        "model": "scripted",
        "stream": "synthetic demo",
        "language": "auto",
        "clips": len(DEMO_SENTENCES),
        "audio_s": round(audio_s, 2),
        "words": len(engine.transcript.words),
        "wer": wer([expected], [engine.transcript.text()]),
        "offline_wer": None,
        "cer": cer([expected], [engine.transcript.text()]),
        **latency_summary(engine.transcript.words),
        "rewrites_per_100": engine.transcript.rewrites_per_100(),
        "rtf": rtf(compute_s=engine.compute_s, audio_s=audio_s),
        "language_accuracy": language_accuracy(utterances, sentences),
        "utterances": len(engine.utterances),
    }


def run_oracle() -> tuple[CaptionEngine, dict]:
    """The demo stream through the engine on a virtual clock, without the server: the 'oracle' results row."""
    audio, script = demo_stream()
    engine = demo_engine(script, VirtualClock())
    simulate(audio, engine, block_s=0.1)
    return engine, oracle_metrics(engine, script, len(audio) / SAMPLE_RATE)


class _Listener(threading.Thread):
    """A WebSocket client that records every message until the server says the stream stopped."""

    def __init__(self, url: str) -> None:
        super().__init__(daemon=True)
        self.url = url.replace("http://", "ws://") + "/ws"
        self.messages: list[dict] = []
        self.ready = threading.Event()
        self.done = threading.Event()
        self.error: Exception | None = None

    def run(self) -> None:
        from websockets.sync.client import connect

        try:
            with connect(self.url, open_timeout=10) as ws:
                for raw in ws:
                    message = json.loads(raw)
                    self.messages.append(message)
                    if message["type"] == "caption":
                        self.ready.set()
                    if message["type"] == "status" and message["state"] == "stopped":
                        break
        except Exception as error:  # surfaced by run_demo
            self.error = error
        finally:
            self.ready.set()
            self.done.set()


def _print_update(update: CaptionUpdate) -> None:
    committed = " ".join(w.text for w in update.committed)
    partial = " ".join(w.text for w in update.partial)
    marker = "final" if update.final else ""
    print(f"  {update.time:6.2f}s  {update.language or '--'}  + {committed!r:42}  ~ {partial!r} {marker}")


def run_demo(out_dir: Path = Path("out"), *, quiet: bool = False) -> DemoResult:
    """Run the demo end to end, offline, and write demo.{srt,vtt,txt} and demo_metrics.json to `out_dir`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    audio, script = demo_stream()
    engine = demo_engine(script, VirtualClock())
    hub = CaptionHub(source="demo")

    def publish(update: CaptionUpdate) -> None:
        hub.publish(update)
        if not quiet:
            _print_update(update)

    with BackgroundServer(create_app(hub)) as server:
        listener = _Listener(server.url)
        listener.start()
        if not listener.ready.wait(10) or listener.error:
            raise RuntimeError(f"WebSocket client could not connect: {listener.error}")
        if not quiet:
            print(f"Demo: {len(audio) / SAMPLE_RATE:.1f} s of synthetic audio, scripted oracle ASR, {server.url}")
            print("  clock    lang  committed in this update                      partial words")
        simulate(audio, engine, block_s=0.1, on_update=publish)
        hub.set_status("stopped")
        if not listener.done.wait(10) or listener.error:
            raise RuntimeError(f"WebSocket client did not finish: {listener.error}")
        files = []
        for route, name in (("captions.srt", "demo.srt"), ("captions.vtt", "demo.vtt"), ("transcript.txt", "demo.txt")):
            with urllib.request.urlopen(f"{server.url}/{route}", timeout=10) as response:
                (out_dir / name).write_bytes(response.read())
            files.append(out_dir / name)

    metrics = oracle_metrics(engine, script, len(audio) / SAMPLE_RATE)
    (out_dir / "demo_metrics.json").write_text(json.dumps(metrics, indent=1) + "\n", encoding="utf-8")
    files.append(out_dir / "demo_metrics.json")
    captions = [m for m in listener.messages if m["type"] == "caption"]
    ws_text = " ".join(m["new_committed"] for m in captions[1:] if m["new_committed"])
    result = DemoResult(
        text=engine.transcript.text(),
        expected_text=" ".join(w.text for w in script),
        ws_text=ws_text,
        ws_messages=len(listener.messages),
        languages=[u.language or "" for u in engine.utterances],
        metrics=metrics,
        files=files,
    )
    if not quiet:
        print(
            f"\nWebSocket client received {result.ws_messages} messages; final text matches the script: "
            f"{result.ws_text == result.expected_text}"
        )
        print(
            "Oracle metrics (scripted ASR, zero ASR compute): "
            f"partial p50 {metrics['partial_p50']:.2f} s, final p50 {metrics['final_p50']:.2f} s, "
            f"rewrites {metrics['rewrites_per_100']:.0f} per 100 words, languages {result.languages}"
        )
        print("Wrote " + ", ".join(str(f) for f in files))
    return result


def serve_demo(host: str = "127.0.0.1", port: int = 8000, loop: bool = True) -> None:
    """The demo in real time for a person to watch: http://host:port, replayed until Ctrl+C."""
    audio, script = demo_stream()
    hub = CaptionHub(source="demo")
    with BackgroundServer(create_app(hub), host=host, port=port) as server:
        print(f"Caption page: {server.url}  (Ctrl+C to stop)")
        try:
            while True:
                clock = RealClock()
                engine = demo_engine(script, clock)
                with ArraySource(audio, realtime=True, block_s=0.1) as source:
                    clock.restart()
                    run_live(source, engine, on_update=hub.publish)
                if not loop:
                    break
                time.sleep(3.0)
        except KeyboardInterrupt:
            pass
        hub.set_status("stopped")
