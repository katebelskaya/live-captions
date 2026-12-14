# live-captions

Real-time Polish and English captions for meetups and talks, on a laptop CPU, shaped for Deaf and hard-of-hearing
readers.

**The problem.** Meetups and talks rarely have captions, so Deaf and hard-of-hearing people in the room miss much of
what is said. Human captioners are scarce (scarcer still for Polish), and cloud captioning needs accounts and sends
the room's audio away.

**What this does.** A laptop microphone feeds streaming Whisper (int8 on CPU, `tiny` to `large-v3-turbo`), gated by Silero VAD
and stabilized with LocalAgreement, into a full-screen caption page that any browser in the room can open: two
rolling lines of large, high-contrast text. Polish and English, set per session or detected per utterance. SRT and
WebVTT files come out at the end for the recording. Nothing leaves the laptop, and no account is needed.

![The caption page in dark mode: two rolling lines of large white text, the newest words in a lighter shade](docs/img/caption-page.jpg)

*The caption page during `make serve-demo`. The lighter words at the end are still settling; `P` hides them.*

## Architecture

```mermaid
flowchart LR
    mic["Microphone<br/>(sounddevice)"] --> blocks["Audio blocks<br/>0.1 s"]
    file["Audio file<br/>(PyAV; paced or simulated)"] --> blocks
    blocks --> vad["Silero VAD v6<br/>onnxruntime, 32 ms frames"]
    vad -->|"speech only, with 0.2 s pre-roll"| buffer["Speech buffer<br/>cut at sentence ends"]
    buffer -->|"every 1 s of new speech"| asr["faster-whisper, tiny to large-v3-turbo<br/>int8, CPU, word timestamps"]
    lang["Language: pl or en<br/>set, or detected per utterance"] --> asr
    asr --> la["LocalAgreement-2<br/>commit what 2 decodes agree on"]
    vad -->|"0.5 s of silence"| final["Utterance end<br/>last decode, commit all"]
    final --> hub
    la -->|"committed + unconfirmed words"| hub["Caption hub"]
    hub -->|WebSocket| page["Caption page<br/>2 rolling lines, 56 px, 7:1 contrast"]
    hub --> files["SRT · VTT · TXT"]
```

## Results

From `make eval` on the FLEURS test sample (6.3 minutes of English and Polish speech). **Partial** is the time from the
end of a spoken word to its appearance on screen; **final** is the time until it stops changing.

| Mode | Model | Stream (language) | Audio | WER | WER offline | CER | Partial p50 / p95 (s) | Final p50 / p95 (s) | Rewrites per 100 words | RTF | Language ID |
|---|---|---|---|---|---|---|---|---|---|---|---|
| real | tiny | en (set) | 3.5 min | 15.5% | 16.6% | 7.1% | 0.73 / 1.81 | 1.77 / 3.53 | 44 | 0.27 | – |
| real | tiny | en (set, prompt 200 chars) | 3.5 min | 22.3% | 16.6% | 12.7% | 0.77 / 2.50 | 1.80 / 3.84 | 56 | 0.28 | – |
| real | tiny | pl (set) | 3.4 min | 59.7% | 55.7% | 18.8% | 1.07 / 4.29 | 2.33 / 5.13 | 159 | 0.31 | – |
| real | tiny | mixed (auto) | 3.3 min | 41.6% | 38.8% | 16.9% | 0.96 / 4.38 | 1.92 / 5.33 | 122 | 0.34 | 95% |
| real | base | en (set) | 3.5 min | 12.0% | 11.8% | 5.4% | 1.02 / 1.82 | 2.06 / 3.31 | 36 | 0.41 | – |
| real | base | pl (set) | 3.4 min | 47.4% | 38.8% | 13.9% | 1.35 / 3.53 | 2.47 / 4.64 | 95 | 0.48 | – |
| real | base | mixed (auto) | 3.3 min | 30.0% | 24.5% | 11.1% | 1.26 / 3.76 | 2.28 / 5.16 | 79 | 0.56 | 100% |
| oracle | scripted | synthetic demo (auto) | 0.3 min | 0.0% | – | 0.0% | 0.44 / 0.87 | 1.37 / 1.87 | 20 | 0.00 | 100% |

Run on 2026-12-12 with live-captions 0.1.0: 12th Gen Intel(R) Core(TM) i9-12900H, 4 threads for the ASR (1-minute load average 6.6 at the start and 6.8 at the end, out of 20 logical CPUs), faster-whisper 1.2.1, CTranslate2 4.9.2, int8, beam 1. Data: FLEURS test, 40 clips (6.3 min), revision 70bb2e8. Latency is computation-aware simulated real time (SPEC.md section 6). The oracle row uses a scripted recognizer on synthetic audio.

Details and the machine-readable results: [docs/results/](docs/results/results.md).

### What the numbers show

- **English streams well on a laptop CPU.** Streaming keeps the offline accuracy: `base` scores 12.0% WER
  against 11.8% decoding each clip whole, and `tiny` 15.5% against 16.6%. Words appear 0.73 s (`tiny`) to
  1.02 s (`base`) after they are spoken and settle 1.77 to 2.06 s after (medians). Both models keep up with live
  speech with room to spare: a real-time factor of 0.27 to 0.56 on 4 threads.
- **Model size drives Polish accuracy.** Decoding whole clips, Polish WER falls from 55.7% with `tiny` to 38.8% with
  `base`, and streaming WER by 12 points. The pipeline treats Polish exactly as English, so `small`, `medium` and
  `large-v3-turbo` run through the same engine and evaluation (`--model`, `--models`).
- **Language switching is reliable.** In the mixed stream the language is right for every utterance with `base`
  and for 95% with `tiny`.
- **Stabilization keeps the screen calm.** Committed words never move; unconfirmed words (36 to 44 rewrites per 100
  in English, 95 to 159 in Polish) show in a lighter shade, and `P` hides them.
- **The delay floor comes from the policy, not the model.** The oracle row, with no decoding time at all, still shows
  0.44 s and 1.37 s: a decode for every second of new speech, and a second agreeing decode before a word is final.
- **A prompt of earlier text hurts.** With a 200-character prompt, `tiny` goes from 15.5% to 22.3% WER on English,
  so it is off by default.
- **The numbers reproduce.** A [second run](docs/results/results-repeat.md) of the same code matched every WER
  except `base` on Polish (49.8% against 47.4%) and on the mixed stream (29.5% against 30.0%), and median
  latencies agreed within 0.05 s except one (2.60 s against 2.47 s).

### What the evaluation caught

End-to-end runs on real speech found four failure modes that unit tests with a scripted recognizer cannot reach, and
each fix is measured:

1. **A repetition loop, carried forward.** `tiny` fell into a loop of CJK tokens and "Subscribe.", and the prompt of
   earlier text fed it into later decodes: 42% WER on the English stream against 17% offline. Now a repetitive
   result is retried once at a higher temperature, a looping hypothesis is cut, words outside the Latin script are
   dropped, each decode has a token budget, and the prompt is off (the prompt row above shows what it costs).
2. **One loop, one backlog.** Retried at five temperatures, a single looping buffer held the engine long enough to
   push the p95 latency of `base` on the mixed stream to 24 s. One retry keeps the worst case bounded.
3. **A VAD that stopped listening.** Run as one long stream, Silero VAD kept two English clips that followed Polish
   ones at speech probabilities of 0.1 to 0.3, so their opening sentences never reached the recognizer. The same
   audio scored 0.9 and above from a clean state. Clearing the VAD state at each utterance end and after 5 s of
   silence took `base` on the mixed stream from 37% to 30% WER.
4. **A gain that did not reproduce.** A setting that skips hallucinated phrases at pauses ("Wydaje się, że...")
   looked like a 4.6-point gain on Polish in one A/B run and vanished in the full run, so it stayed out, and the
   evaluation now seeds the sampler used by the retry.

## Run it

Python 3.12 and [uv](https://docs.astral.sh/uv/). No keys, no accounts.

```bash
make setup        # uv sync --all-extras
make demo         # offline: synthetic audio, scripted ASR, the real engine, server and WebSocket; writes out/demo.*
make serve-demo   # the same in real time on http://127.0.0.1:8000
make test         # the test suite, offline
make ci           # lint + tests + demo, as in CI
```

With real speech recognition:

```bash
make model                                                     # tiny (78 MB) and base (148 MB) into the local cache
uv run live-captions model --models small                      # or medium, large-v3-turbo
uv run live-captions run --input talk.wav --serve              # a file, paced in real time, on the caption page
uv run live-captions run --input talk.wav --fast               # a file in simulated real time, no waiting
uv run live-captions run --input mic --model base --serve      # live; needs `uv sync --extra mic` and PortAudio
make eval                                                      # the evaluation below (fetches the FLEURS sample)
```

Open the page on the projector or a second screen. `+`/`-` change the size, `T` the theme, `P` hides unconfirmed
words, `H` the controls, `F` goes full screen. Settings stay per browser, and a URL can set them for a dedicated
screen: `/?size=96&theme=dark&partials=0`. Optional settings live in `.env` (see `.env.example`).

## How it is evaluated

- **Data.** 40 FLEURS test clips (20 English, 20 Polish, 6.3 minutes, CC BY 4.0), selected by rule and pinned by
  SHA-256 in `data/fleurs.lock.json`. The fetcher streams the dataset archives and stops after the clips it needs.
- **Streams.** Clips joined with a second of silence into talk-like streams: English (language set), Polish
  (language set), and a mixed stream that alternates the two (language detected per utterance).
- **Computation-aware real time.** Audio blocks "arrive" every 0.1 s on a virtual clock. Every decode is timed on
  the real CPU and its time is added to the clock, and while the engine is busy, blocks queue up exactly as they
  would live. The latency is what a live run on this machine would show, without waiting in real time.
- **Metrics.** WER and CER (jiwer, after normalization that keeps Polish letters); the same model decoding each
  whole clip offline, to show what streaming costs; partial latency (end of a word to its appearance on screen) and
  final latency (end of a word to its final form), p50 and p95 over words; rewrites per 100 words (words taken back
  from the screen); real-time factor; language-ID accuracy per utterance.
- **Oracle row.** A scripted recognizer on synthetic audio, with zero decoding time: the latency floor that the
  streaming policy alone imposes.

Definitions are in [SPEC.md](SPEC.md) (sections 6 and 7); the code is `src/live_captions/evaluate.py`.

## Accessibility

Caption text at 7:1 contrast or more in both themes (WCAG 2.2 AAA), 56 px by default and adjustable, two rolling
lines of at most 42 characters, left-aligned, no motion, a visible notice when the connection drops, and committed
text (not the changing partial words) sent to screen readers and braille displays. The reasons and the checks are
in [docs/ACCESSIBILITY.md](docs/ACCESSIBILITY.md); the test suite fails if a contrast pair or default drifts. Two
procedures ship for the checks that need a room and people: a [live microphone test](docs/LIVE-MIC-TEST.md) and a
[display check with Deaf and hard-of-hearing users](docs/DEAF-USER-TESTING.md).

## Roadmap

- GPU and distilled models for the larger Whisper sizes, and custom vocabulary for speaker names and jargon.
- A correction view for a human captioner to fix words live.
- Speaker labels and sound tags such as [applause].
- HTTPS, a QR code to open captions on phones, and several screens or rooms.
- Live monitoring of the real-time factor and latency, with an alert when captions fall behind.
- Polish-English translation as a second caption track.

## Repository

| Path | What |
|---|---|
| `SPEC.md` | scope, rules, interfaces, metrics and the acceptance tests |
| `CONTRIBUTING.md` | setup, commands, conventions and the test gate |
| `src/live_captions/` | engine, VAD, ASR, stabilizer, captions, server and page, data, evaluation, CLI |
| `tests/` | the acceptance tests, one file per group in `SPEC.md` |
| `docs/` | accessibility choices, the two human test procedures, the latest results |
| `DATA.md` | datasets and models, with sources and licenses |

Specification before code: `SPEC.md` sets the behavior and the acceptance tests, and the code follows them.

## License

Apache-2.0 ([LICENSE](LICENSE)). Data and model licenses are in [DATA.md](DATA.md).
