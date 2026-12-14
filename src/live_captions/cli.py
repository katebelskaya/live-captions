"""Command line: `live-captions demo | run | fetch-data | model | eval`."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import threading
from pathlib import Path

ENV_FILE = Path(".env")


def load_env(path: Path = ENV_FILE) -> None:
    """Read KEY=VALUE lines from .env without overriding the environment."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _write_exports(words, out_dir: Path, stem: str) -> list[Path]:
    from live_captions.captions import build_cues, to_srt, to_vtt, transcript_text

    out_dir.mkdir(parents=True, exist_ok=True)
    cues = build_cues(words)
    files = {
        out_dir / f"{stem}.srt": to_srt(cues),
        out_dir / f"{stem}.vtt": to_vtt(cues),
        out_dir / f"{stem}.txt": transcript_text(words),
    }
    for path, content in files.items():
        path.write_text(content, encoding="utf-8")
    return list(files)


def cmd_demo(args: argparse.Namespace) -> int:
    from live_captions.demo import run_demo, serve_demo

    if args.serve:
        serve_demo(args.host, args.port, loop=not args.once)
    else:
        run_demo(Path(args.out))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from live_captions.asr import FasterWhisperAsr
    from live_captions.clock import RealClock, VirtualClock
    from live_captions.engine import CaptionEngine, EngineConfig
    from live_captions.metrics import latency_summary, rtf
    from live_captions.server import BackgroundServer, CaptionHub, create_app
    from live_captions.simulate import run_live, simulate
    from live_captions.sources import FileSource, MicSource, load_audio
    from live_captions.vad import SileroVad

    mic = args.input == "mic"
    if mic and args.fast:
        print("--fast needs a file input", file=sys.stderr)
        return 2
    asr = FasterWhisperAsr(args.model, cpu_threads=args.threads)
    clock = VirtualClock() if args.fast else RealClock()
    engine = CaptionEngine(asr, SileroVad(), EngineConfig(), clock, language=args.language)
    hub = CaptionHub(source="mic" if mic else "file")
    server = BackgroundServer(create_app(hub), host=args.host, port=args.port).start() if args.serve else None
    if server:
        print(f"Caption page: {server.url}")

    def on_update(update) -> None:
        hub.publish(update)
        text = " ".join(w.text for w in update.committed)
        if text:
            print(text, end="\n" if update.final else " ", flush=True)

    stem = "mic" if mic else Path(args.input).stem
    audio_s = 0.0
    try:
        if args.fast:
            audio = load_audio(args.input)
            audio_s = len(audio) / 16000
            simulate(audio, engine, block_s=0.1, on_update=on_update)
        else:
            source = MicSource(device=args.device) if mic else FileSource(args.input, realtime=True)
            stop = threading.Event()
            with source:
                assert isinstance(clock, RealClock)
                clock.restart()
                try:
                    run_live(source, engine, on_update=on_update, stop=stop)
                except KeyboardInterrupt:
                    stop.set()
                    for update in engine.finish():
                        on_update(update)
            audio_s = clock.now()
        hub.set_status("stopped")
        files = _write_exports(engine.transcript.words, Path(args.out), stem)
        summary = {
            **latency_summary(engine.transcript.words),
            "rewrites_per_100": engine.transcript.rewrites_per_100(),
            "rtf": rtf(compute_s=engine.compute_s, audio_s=audio_s),
            "words": len(engine.transcript.words),
        }
        print("\n" + json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in summary.items()}))
        print("Wrote " + ", ".join(str(f) for f in files))
        if server and not args.fast:
            print("Captions stay on the page until Ctrl+C.")
            with contextlib.suppress(KeyboardInterrupt):
                threading.Event().wait()
    finally:
        if server:
            server.stop()
    return 0


def cmd_fetch(args: argparse.Namespace) -> int:
    from live_captions.data import fetch

    infos = fetch(Path(args.out), Path(args.lock), per_language=args.per_language)
    seconds = sum(i.duration_s for i in infos)
    print(f"{len(infos)} clips, {seconds / 60:.1f} min, checked against {args.lock}")
    return 0


def cmd_model(args: argparse.Namespace) -> int:
    from live_captions.asr import download_model

    for model in args.models.split(","):
        print(model, download_model(model.strip()))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from live_captions.evaluate import evaluate, results_markdown

    rows = evaluate(
        [m.strip() for m in args.models.split(",")],
        data_dir=Path(args.data),
        lock_path=Path(args.lock),
        out_dir=Path(args.out),
        docs_dir=Path(args.docs),
        threads=args.threads,
        with_oracle=not args.no_oracle,
    )
    print(results_markdown(rows))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="live-captions", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="offline end-to-end demo with the scripted ASR")
    demo.add_argument("--serve", action="store_true", help="play it in real time on the caption page")
    demo.add_argument("--once", action="store_true", help="with --serve: play once instead of looping")
    demo.add_argument("--host", default=_env("LC_HOST", "127.0.0.1"))
    demo.add_argument("--port", type=int, default=int(_env("LC_PORT", "8000")))
    demo.add_argument("--out", default="out")
    demo.set_defaults(func=cmd_demo)

    run = sub.add_parser("run", help="captions from an audio file or the microphone")
    run.add_argument("--input", required=True, help="an audio file, or 'mic'")
    run.add_argument(
        "--model", default=_env("LC_MODEL", "tiny"), choices=["tiny", "base", "small", "medium", "large-v3-turbo"]
    )
    run.add_argument("--language", default=_env("LC_LANGUAGE", "auto"), choices=["auto", "pl", "en"])
    run.add_argument("--threads", type=int, default=int(_env("LC_THREADS", "4")))
    run.add_argument("--device", default=os.environ.get("LC_DEVICE") or None, help="microphone name or index")
    run.add_argument("--serve", action="store_true", help="show the caption page")
    run.add_argument("--host", default=_env("LC_HOST", "127.0.0.1"))
    run.add_argument("--port", type=int, default=int(_env("LC_PORT", "8000")))
    run.add_argument("--fast", action="store_true", help="file input: simulate real time without waiting")
    run.add_argument("--out", default="out")
    run.set_defaults(func=cmd_run)

    fetch = sub.add_parser("fetch-data", help="download the FLEURS evaluation sample")
    fetch.add_argument("--per-language", type=int, default=20)
    fetch.add_argument("--out", default="data/fleurs")
    fetch.add_argument("--lock", default="data/fleurs.lock.json")
    fetch.set_defaults(func=cmd_fetch)

    model = sub.add_parser("model", help="download the speech models into the local cache")
    model.add_argument("--models", default="tiny,base")
    model.set_defaults(func=cmd_model)

    ev = sub.add_parser("eval", help="run the evaluation on the FLEURS sample")
    ev.add_argument("--models", default="tiny,base")
    ev.add_argument("--threads", type=int, default=4)
    ev.add_argument("--data", default="data/fleurs")
    ev.add_argument("--lock", default="data/fleurs.lock.json")
    ev.add_argument("--out", default="results")
    ev.add_argument("--docs", default="docs/results")
    ev.add_argument("--no-oracle", action="store_true", help="leave out the oracle row")
    ev.set_defaults(func=cmd_eval)
    return parser


def main(argv: list[str] | None = None) -> int:
    load_env()
    args = build_parser().parse_args(argv)
    if getattr(args, "device", None) and str(args.device).isdigit():
        args.device = int(args.device)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
