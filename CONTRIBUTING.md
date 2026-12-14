# Contributing to live-captions

This page is for anyone changing the code: setup, the commands you will use, the conventions the code follows, and
the checks every change must pass. Behavior, interfaces and acceptance tests are defined in [SPEC.md](SPEC.md);
read the section for the part you are changing before you start.

## Setup

- Linux, macOS or WSL with Python 3.12 and [uv](https://docs.astral.sh/uv/): `make setup` runs
  `uv sync --all-extras`.
- No ffmpeg binary is needed: audio files are decoded with PyAV, which comes with faster-whisper.
- The `mic` extra (sounddevice) needs PortAudio on Linux (`sudo apt install libportaudio2`). Nothing else uses it.
- The speech models download from Hugging Face on demand and stay in the local cache: `tiny` (78 MB) and `base`
  (148 MB). `make test` and `make demo` never download anything.

## Commands

| Command | What it does |
|---|---|
| `make setup` | install the environment |
| `make lint` | `ruff check` and `ruff format --check` |
| `make format` | apply ruff fixes and formatting |
| `make test` | the test suite, offline; the `tiny` integration test is skipped when the model is not cached |
| `make demo` | the offline end-to-end demo with the scripted ASR (synthetic audio, real engine, real server) |
| `make serve-demo` | the same demo in real time on http://127.0.0.1:8000 |
| `make data` | fetch the FLEURS sample and check it against `data/fleurs.lock.json` |
| `make model` | download the `tiny` and `base` models into the local cache |
| `make eval` | the real evaluation; writes `docs/results/` |
| `make ci` | lint, tests and demo, as the CI workflow runs them |

## Where things are

| Module | Role |
|---|---|
| `vad.py` | Silero and energy VAD, and the utterance gate |
| `asr.py` | faster-whisper, with the guards against runaway output |
| `stabilizer.py` | LocalAgreement |
| `engine.py` | decode cadence, utterance ends, buffer trimming, language choice, the transcript |
| `clock.py`, `simulate.py` | virtual and real clocks, the simulation and live drivers |
| `sources.py` | files and the microphone |
| `captions.py` | line layout, SRT and WebVTT |
| `metrics.py`, `evaluate.py` | scoring and the evaluation protocol |
| `server.py`, `static/` | the caption page and its WebSocket feed |
| `data.py` | the FLEURS sample |
| `scripted.py`, `demo.py` | the scripted ASR and VAD, synthetic audio, the demo |
| `cli.py` | the `live-captions` command |

Tests live in `tests/`, one file per acceptance test group in `SPEC.md` section 8.

## Conventions

- **Specification before code.** A change in behavior starts in `SPEC.md`, with the acceptance test that checks
  it, and lands in the same commit as the code.
- **No wall clock in the logic.** The VAD gate, stabilizer, engine, captions and metrics do no I/O and take time
  from a `Clock`, so the tests and the evaluation run faster than real time and give the same latency as a live run.
- **A scripted stand-in for every model.** `ScriptedAsr` stands in for speech recognition, `EnergyVad` or scripted probabilities
  for the VAD, so the tests and the demo run offline without accounts.
- **Two time axes.** Stream time is a position in the audio, clock time is when something became available. Names
  say which: `start` and `end` for stream time, `*_at` for clock time, `*_s` for durations.
- **Accessibility targets are tests.** The contrast, size and layout targets in `SPEC.md` section 5 are checked by
  `tests/test_accessibility.py`. A change to a display default comes with its reason in `docs/ACCESSIBILITY.md`.
- **Real numbers only.** Results in the README come from `make eval` and live in `docs/results/`; numbers from the
  scripted ASR are labeled "oracle".
- **Comments say why.** The code says what it does; a comment explains a reason the code cannot show.
- **Data and models.** Anything new that is downloaded or committed goes into `DATA.md` with its source and license.
  No personal data in code, docs or fixtures.

## The test gate

Every change passes `make ci`: `ruff check`, `ruff format --check`, the test suite and the demo. Do not loosen a
threshold or skip a test to get green: fix the code, or change `SPEC.md` and its test on purpose in the same
commit. A change that can move recognition accuracy or latency also needs `make eval`, with `docs/results/` and the
README table updated in the same pull request.

## Checks that need people

Changes to the caption page should be checked with Deaf and hard-of-hearing users
([docs/DEAF-USER-TESTING.md](docs/DEAF-USER-TESTING.md)), and changes to audio input with a live microphone in a
room ([docs/LIVE-MIC-TEST.md](docs/LIVE-MIC-TEST.md)).
