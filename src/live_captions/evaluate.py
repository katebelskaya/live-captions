"""The evaluation: FLEURS clips joined into talk-like streams, played through the engine on a virtual clock.

See SPEC.md section 7 for the protocol. Results go to `docs/results/` (committed) and per-run details with the
transcripts to `results/runs/` (not committed).
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import json
import os
import platform
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, replace
from importlib import metadata
from pathlib import Path
from typing import Literal

import numpy as np

from live_captions import __version__
from live_captions.asr import MODELS, FasterWhisperAsr
from live_captions.clock import VirtualClock
from live_captions.data import FLEURS_REVISION, Clip, load_clips
from live_captions.engine import CaptionEngine, EngineConfig
from live_captions.metrics import cer, language_accuracy, latency_summary, rtf, wer
from live_captions.simulate import simulate
from live_captions.types import SAMPLE_RATE
from live_captions.vad import SileroVad


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    language: str
    text: str


@dataclass(frozen=True)
class Stream:
    name: str
    language: Literal["en", "pl", "auto"]
    audio: np.ndarray
    segments: list[Segment]
    clips: list[Clip]

    @property
    def duration_s(self) -> float:
        return len(self.audio) / SAMPLE_RATE

    @property
    def reference(self) -> str:
        return " ".join(s.text for s in self.segments)


def build_stream(name: str, language: str, clips: Sequence[Clip], gap_s: float = 1.0) -> Stream:
    """Join clips with `gap_s` of silence between them, keeping each clip's own leading and trailing silence."""
    gap = np.zeros(round(gap_s * SAMPLE_RATE), dtype=np.float32)
    parts, segments, t = [], [], 0.0
    for i, clip in enumerate(clips):
        if i:
            parts.append(gap)
            t += gap_s
        parts.append(clip.audio)
        segments.append(Segment(t, t + clip.duration_s, clip.language, clip.text))
        t += clip.duration_s
    return Stream(name, language, np.concatenate(parts), segments, list(clips))


def make_streams(clips: Sequence[Clip], mixed_per_language: int = 10) -> list[Stream]:
    english = [c for c in clips if c.language == "en"]
    polish = [c for c in clips if c.language == "pl"]
    mixed: list[Clip] = []
    for en, pl in zip(english[:mixed_per_language], polish[:mixed_per_language], strict=False):
        mixed += [en, pl]
    return [
        build_stream("en", "en", english),
        build_stream("pl", "pl", polish),
        build_stream("mixed", "auto", mixed),
    ]


def run_stream(asr, stream: Stream, config: EngineConfig, block_s: float = 0.1) -> tuple[dict, dict]:
    # A repetitive decode is retried at temperature 0.5, which samples; a fixed seed makes two runs comparable.
    _seed()
    engine = CaptionEngine(asr, SileroVad(), config, VirtualClock(), language=stream.language)
    simulate(stream.audio, engine, block_s=block_s)
    hypothesis = engine.transcript.text()
    utterances = [(u.start, u.end if u.end is not None else u.start, u.language) for u in engine.utterances]
    references = [(s.start, s.end, s.language) for s in stream.segments]
    row = {
        "mode": "real",
        "model": asr.name.removeprefix("faster-whisper-"),
        "stream": stream.name,
        "language": stream.language,
        "clips": len(stream.clips),
        "audio_s": round(stream.duration_s, 2),
        "words": len(engine.transcript.words),
        "wer": wer([stream.reference], [hypothesis]),
        "cer": cer([stream.reference], [hypothesis]),
        **latency_summary(engine.transcript.words),
        "rewrites_per_100": engine.transcript.rewrites_per_100(),
        "rtf": rtf(compute_s=engine.compute_s, audio_s=stream.duration_s),
        "language_accuracy": language_accuracy(utterances, references) if stream.language == "auto" else None,
        "utterances": len(engine.utterances),
    }
    details = {
        "row": row,
        "reference": stream.reference,
        "hypothesis": hypothesis,
        "utterances": [{"start": a, "end": b, "language": lang} for a, b, lang in utterances],
        "decodes": len(engine.decodes),
    }
    return row, details


def _seed(seed: int = 0) -> None:
    try:
        import ctranslate2
    except ImportError:
        return
    ctranslate2.set_random_seed(seed)


def offline_wer(asr, clips: Sequence[Clip]) -> float:
    """One decode per whole clip, language set, same decoding settings: what streaming is compared against."""
    _seed()
    hypotheses = []
    for clip in clips:
        words = asr.transcribe(clip.audio, offset=0.0, language=clip.language, prompt="").words
        hypotheses.append(" ".join(w.text for w in words))
    return wer([c.text for c in clips], hypotheses)


def code_identity(repo: Path | None = None) -> dict:
    """What the evaluation ran: the package version, plus the git commit when the working tree is clean.

    A commit with uncommitted changes on top does not describe the code that ran, so it is left out.
    """
    identity: dict = {"version": __version__}
    try:
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, check=True
        ).stdout
        if not status.strip():
            head = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
            ).stdout.strip()
            identity["commit"] = head
    except (OSError, subprocess.CalledProcessError):
        pass
    return identity


def machine() -> dict:
    cpu = platform.processor() or platform.machine()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    versions = {}
    for package in ("faster-whisper", "ctranslate2", "onnxruntime", "numpy", "jiwer"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return {"cpu": cpu, "logical_cpus": os.cpu_count(), "python": platform.python_version(), "versions": versions}


def evaluate(
    models: Sequence[str] = ("tiny", "base"),
    *,
    data_dir: Path = Path("data/fleurs"),
    lock_path: Path = Path("data/fleurs.lock.json"),
    out_dir: Path = Path("results"),
    docs_dir: Path = Path("docs/results"),
    threads: int = 4,
    block_s: float = 0.1,
    with_oracle: bool = True,
    variants: Sequence[tuple[str, dict]] = (("prompt 200 chars", {"prompt_chars": 200}),),
    log=lambda line: print(line, flush=True),
) -> list[dict]:
    """Run every model on every stream, then each variant (an engine setting changed) with the smallest model on
    the English stream."""
    load_start = os.getloadavg()
    identity = code_identity()  # before anything is written, so it describes the code as it ran
    clips = load_clips(data_dir, lock_path)
    streams = make_streams(clips)
    config = EngineConfig()
    rows: list[dict] = []
    runs_dir = Path(out_dir) / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    for model in models:
        asr = FasterWhisperAsr(model, cpu_threads=threads)
        # The opening call loads weights and allocates buffers; keep that one-off cost out of the latency numbers.
        asr.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), offset=0.0, language="en", prompt="")
        for stream in streams:
            log(f"{model:5} {stream.name:6} {stream.duration_s / 60:4.1f} min ...")
            runs = [("default", config)]
            if model == models[0] and stream.name == "en":
                runs += [(label, replace(config, **changes)) for label, changes in variants]
            offline = offline_wer(asr, stream.clips)
            for label, engine_config in runs:
                row, details = run_stream(asr, stream, engine_config, block_s)
                row["variant"] = label
                row["offline_wer"] = offline
                rows.append(row)
                suffix = "" if label == "default" else "-" + label.replace(" ", "-")
                (runs_dir / f"{model}-{stream.name}{suffix}.json").write_text(
                    json.dumps(details, ensure_ascii=False, indent=1), encoding="utf-8"
                )
                log(
                    f"      {label}: WER {row['wer']:.3f} (offline {offline:.3f})  partial p50 "
                    f"{row['partial_p50']:.2f} s  final p50 {row['final_p50']:.2f} s  RTF {row['rtf']:.2f}"
                )
    if with_oracle:
        from live_captions.demo import run_oracle

        rows.append(run_oracle()[1] | {"variant": "default"})
    meta = {
        "date": dt.date.today().isoformat(),
        **identity,
        "machine": machine(),
        "load_average": {"start": [round(x, 1) for x in load_start], "end": [round(x, 1) for x in os.getloadavg()]},
        "cpu_threads": threads,
        "block_s": block_s,
        "engine": {k: v for k, v in config.__dict__.items() if k != "vad"} | {"vad": config.vad.__dict__},
        "decoding": {"compute_type": "int8", "beam_size": 1, "temperature": 0.0, "word_timestamps": True},
        "models": {m: {"repo": MODELS[m][0], "revision": MODELS[m][1]} for m in models},
        "data": {
            "dataset": "google/fleurs",
            "revision": FLEURS_REVISION,
            "split": "test",
            "clips": len(clips),
            "audio_s": round(sum(c.duration_s for c in clips), 1),
        },
    }
    write_results(rows, meta, Path(docs_dir))
    write_results(rows, meta, Path(out_dir))
    return rows


COLUMNS = [
    "mode", "model", "stream", "language", "variant", "clips", "audio_s", "words", "wer", "offline_wer", "cer",
    "partial_p50", "partial_p95", "final_p50", "final_p95", "rewrites_per_100", "rtf", "language_accuracy",
    "utterances",
]  # fmt: skip


NONE = "\u2013"  # shown for a value that does not apply


def _pct(x: float | None) -> str:
    return NONE if x is None else f"{100 * x:.1f}%"


def _s(x: float | None) -> str:
    return NONE if x is None else f"{x:.2f}"


def results_markdown(rows: Sequence[dict]) -> str:
    header = (
        "| Mode | Model | Stream (language) | Audio | WER | WER offline | CER | Partial p50 / p95 (s) "
        "| Final p50 / p95 (s) | Rewrites per 100 words | RTF | Language ID |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    lines = []
    for r in rows:
        language = "set" if r["language"] != "auto" else "auto"
        variant = "" if r.get("variant", "default") == "default" else f", {r['variant']}"
        lid = NONE if r.get("language_accuracy") is None else f"{100 * r['language_accuracy']:.0f}%"
        lines.append(
            f"| {r['mode']} | {r['model']} | {r['stream']} ({language}{variant}) | {r['audio_s'] / 60:.1f} min "
            f"| {_pct(r['wer'])} | {_pct(r.get('offline_wer'))} | {_pct(r['cer'])} "
            f"| {_s(r['partial_p50'])} / {_s(r['partial_p95'])} | {_s(r['final_p50'])} / {_s(r['final_p95'])} "
            f"| {r['rewrites_per_100']:.0f} | {r['rtf']:.2f} | {lid} |"
        )
    return header + "\n".join(lines) + "\n"


def write_results(rows: Sequence[dict], meta: dict, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "results.json").write_text(json.dumps({"meta": meta, "rows": list(rows)}, indent=1) + "\n")
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=COLUMNS, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    (folder / "results.csv").write_text(buffer.getvalue())
    m = meta["machine"]
    load = meta.get("load_average", {})
    note = (
        f"Run on {meta['date']} with live-captions {meta['version']}"
        f"{' (commit ' + meta['commit'] + ')' if meta.get('commit') else ''}: {m['cpu']}, "
        f"{meta['cpu_threads']} threads for the ASR "
        f"(1-minute load average {load.get('start', ['?'])[0]} at the start and {load.get('end', ['?'])[0]} at "
        f"the end, out of {m['logical_cpus']} logical CPUs), "
        f"faster-whisper {m['versions']['faster-whisper']}, CTranslate2 {m['versions']['ctranslate2']}, int8, "
        f"beam 1. Data: FLEURS test, {meta['data']['clips']} clips ({meta['data']['audio_s'] / 60:.1f} min), "
        f"revision {meta['data']['revision'][:7]}. Latency is computation-aware simulated real time "
        f"(SPEC.md section 6). Rows labeled oracle use the scripted ASR on synthetic audio.\n"
    )
    (folder / "results.md").write_text(results_markdown(rows) + "\n" + note)
