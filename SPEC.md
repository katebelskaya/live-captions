# live-captions: specification

Version 0.1, December 2026.

## 1. Problem and scope

Meetups and talks rarely have captions, so Deaf and hard-of-hearing people in the room miss much of what is said.
live-captions turns a laptop microphone into large, readable Polish and English captions on a screen, on a CPU, with
no cloud account.

In scope:
- streaming speech recognition with faster-whisper (int8 on CPU; `tiny` and `base` evaluated, `small`, `medium` and
  `large-v3-turbo` selectable);
- voice activity detection with Silero VAD (the ONNX model that ships inside faster-whisper, run with onnxruntime);
- chunked streaming with LocalAgreement-n stabilization (n = 2 by default);
- Polish and English, set per run or detected per utterance (restricted to `pl` and `en`);
- a local caption page (FastAPI, WebSocket, static HTML): large high-contrast text, two rolling lines, adjustable font
  size, dark and light modes;
- transcript export as TXT, SRT and WebVTT;
- inputs: a microphone (sounddevice) and an audio file played in simulated real time;
- an offline evaluation on a fixed FLEURS sample.

Out of scope: speaker labels, translation, GPU inference, cloud speech APIs, sign language video, multi-room relay.

## 2. Terms

| Term | Meaning |
|---|---|
| stream time | seconds since the stream started; audio sample `i` sits at `i / 16000` |
| clock time | seconds since the stream started, on the processing clock (real or virtual) |
| word | text plus start and end in stream time, from the ASR word timestamps |
| hypothesis | the words the ASR returns for the current audio buffer |
| committed word | a word that LocalAgreement confirmed; it never changes afterwards |
| partial words | the rest of the latest hypothesis; they may still change |
| display | committed words followed by partial words, as a viewer sees them |
| utterance | speech between a VAD start and a VAD end |
| update | one change of the display, stamped with the clock time it became available |

## 3. Pipeline

```
source ─► blocks (0.1 s) ─► VAD frames (512 samples = 32 ms) ─► speech buffer
       ─► ASR decode every ≥ min_chunk_s of new speech ─► LocalAgreement ─► updates
       ─► hub ─► caption page (WebSocket) · TXT / SRT / VTT · metrics
```

Rules:
1. **VAD gate.** Audio reaches the speech buffer only inside an utterance. An utterance starts at the frame whose
   speech probability reaches `vad_threshold` (0.5); `speech_pad_s` (0.2 s) of audio before that frame comes from a
   pre-roll buffer. It ends after `min_silence_s` (0.5 s) of frames below `vad_neg_threshold` (0.35); the buffer keeps
   `speech_pad_s` of that silence. The VAD state is cleared at every utterance end and after `reset_after_silence_s`
   (5 s) without speech: in the evaluation's mixed stream, Silero's state carried over from Polish speech kept two
   English clips below the threshold for seconds.
2. **Decode cadence.** Inside an utterance the engine decodes the whole buffer each time at least `min_chunk_s`
   (1.0 s) of new audio has arrived.
3. **Stabilization (LocalAgreement-n).** Words already committed are dropped from a new hypothesis, by timestamp and
   then by matching up to 5 words of overlap. The engine commits the longest common prefix of the last `n` hypotheses,
   comparing normalized text (case-folded, punctuation removed) and keeping the newest surface form.
4. **Utterance end.** When the VAD ends an utterance, the engine decodes the buffer once more, commits every remaining
   word, marks the update `final` and clears the buffer. An utterance shorter than `min_speech_s` (0.25 s) that never
   reached a decode is dropped.
5. **Long speech.** When the buffer passes `trim_s` (15 s), the engine cuts it at the end of the latest committed word
   that ends a sentence (`.`, `?`, `!`, `…`). Past `max_buffer_s` (25 s) it cuts at the latest committed word; if
   nothing is committed yet, it commits the hypothesis up to its last two words and cuts there. With zero compute cost
   the audio passed to the ASR never exceeds `max_buffer_s + min_chunk_s`.
6. **Context.** With `prompt_chars` above 0, each decode gets as prompt the last `prompt_chars` characters of
   committed text that is in the same language and no longer in the buffer. The default is 0 (off): with `tiny`, a
   prompt carried recognition errors into later decodes, and the evaluation keeps a row with a 200-character prompt
   to show the effect.
7. **Language.** With a fixed language, every decode uses it. With `auto`, each decode of an utterance picks the more
   probable of `pl` and `en` until the buffer holds `lang_lock_s` (2.0 s) of audio; the language then stays fixed
   until the utterance ends.
8. **Runaway output.** Decoding is greedy; only a repetitive result (gzip compression ratio above 2.4) is decoded
   once more at temperature 0.5, and a segment that stays repetitive is dropped. A hypothesis is cut where it starts
   looping: at an immediate repeat of a phrase of three or more words, or at the third copy of a shorter one. Each decode may produce at most
   `20 + 10 × seconds` tokens (300 at most). Words with letters outside the Latin script are dropped (Polish and
   English need none). Whisper sometimes writes subtitle credit lines or "Subscribe" over silence (for example
   "Napisy stworzone przez społeczność Amara.org"); whole segments that match these known lines are dropped.

## 4. Interfaces

Python package `live_captions`, Python 3.12.

```python
@dataclass(frozen=True)
class Word:
    text: str
    start: float                 # stream time, s
    end: float                   # stream time, s
    probability: float = 1.0

@dataclass(frozen=True)
class AsrResult:
    words: list[Word]
    language: str
    compute_s: float | None = None    # set by simulated backends; real backends are timed

@dataclass(frozen=True)
class LanguageGuess:
    language: str
    probabilities: dict[str, float]
    compute_s: float | None = None

class AsrBackend(Protocol):
    name: str
    def transcribe(self, audio: np.ndarray, *, offset: float, language: str, prompt: str) -> AsrResult: ...
    def detect_language(self, audio: np.ndarray, *, offset: float, allowed: Sequence[str]) -> LanguageGuess: ...

class VadModel(Protocol):
    frame_samples: int                                      # 512 at 16 kHz
    def probabilities(self, frames: np.ndarray) -> np.ndarray: ...   # [k, frame_samples] -> [k]; keeps state
    def reset(self) -> None: ...

class Clock(Protocol):
    def now(self) -> float: ...
    def charge(self, seconds: float) -> None: ...   # a virtual clock adds compute time; a real clock ignores it

class CaptionEngine:
    def __init__(self, asr: AsrBackend, vad: VadModel, config: EngineConfig, clock: Clock,
                 language: str = "auto") -> None: ...
    def feed(self, samples: np.ndarray) -> list[CaptionUpdate]: ...
    def finish(self) -> list[CaptionUpdate]: ...
    transcript: Transcript

@dataclass(frozen=True)
class CaptionUpdate:
    seq: int
    time: float                              # clock time when the update became available
    committed: tuple[CommittedWord, ...]     # words committed in this update
    partial: tuple[Word, ...]                # current partial words; they replace the previous ones
    language: str | None
    final: bool                              # the utterance ended and all its words are committed
```

Drivers:
- `simulate(audio, engine, *, block_s=0.1, on_update=None)`: computation-aware simulation on a `VirtualClock`
  (section 6).
- `run_live(source, engine, *, on_update=None, stop=None)`: real clock; each step feeds every block that arrived
  while the engine was busy.

Sources deliver float32 mono 16 kHz audio through `read(timeout)` (everything queued since the last read):
`ArraySource(audio, realtime=True, block_s=0.1)`, `FileSource(path, realtime=True, block_s=0.1)` (decoded with
PyAV) and `MicSource(device=None, block_s=0.1)` (extra `mic`).

Captions: `wrap(text, max_chars)`, `build_cues(words, rules)`, `to_srt(cues)`, `to_vtt(cues)`,
`transcript_text(words)`.

Server: `create_app(hub) -> FastAPI`.

| Route | Returns |
|---|---|
| `GET /` | the caption page |
| `GET /static/*` | CSS and JavaScript |
| `WS /ws` | JSON messages: the current state on connect, then one message per update |
| `GET /captions.srt`, `/captions.vtt`, `/transcript.txt` | the transcript so far |
| `GET /healthz` | `{"ok": true}` |

WebSocket messages:

```json
{"type": "caption", "seq": 12, "committed": "<last 400 characters of committed text>",
 "partial": "<partial words>", "new_committed": "<text committed in this update>",
 "language": "pl", "final": false}
{"type": "status", "state": "listening | stopped", "source": "mic | file | demo"}
```

CLI `live-captions`:

| Command | What it does |
|---|---|
| `demo [--serve] [--port N]` | offline end-to-end run: synthetic bilingual audio, oracle ASR, the real engine, a real server and WebSocket client; writes `out/demo.*` |
| `run --input PATH\|mic [--model tiny\|base\|small\|medium\|large-v3-turbo] [--language auto\|pl\|en] [--serve] [--fast]` | captions from a file or the microphone |
| `fetch-data [--per-language 20]` | downloads the FLEURS sample and checks it against `data/fleurs.lock.json` |
| `model [--models tiny,base]` | downloads the pinned models into the local Hugging Face cache |
| `eval [--models tiny,base]` | runs the evaluation; writes `results/` and `docs/results/` |

## 5. Display and caption files

| Property | Target |
|---|---|
| contrast of committed text | at least 7:1 (WCAG 2.2 AAA), dark and light modes |
| contrast of partial words | at least 7:1 |
| contrast of controls | at least 4.5:1 |
| default font size | 56 px, adjustable from 24 to 128 px, kept per browser |
| visible lines | 2, rolling up |
| line length | at most 42 characters (`42ch`) |
| alignment | left, ragged right |
| motion | no animation; nothing flashes |
| partial words | can be hidden; shown in a second shade that still meets 7:1 |
| connection loss | a visible "Captions paused, reconnecting" notice |
| screen readers | committed text goes to a polite live region; partial words do not |

Caption files (SRT and VTT):
- at most 2 lines per cue and `max_chars` (42) per line;
- a new cue starts after sentence-final punctuation, after a pause of at least 0.6 s, when the text would need a
  third line, or when the cue would pass 6 s;
- a cue lasts at least 1.0 s unless the next cue starts sooner; cues never overlap;
- times come from the word timestamps (stream time), not from display time.

## 6. Latency accounting and simulation

For every committed word `w` of a run:
- `end(w)`: its end in stream time, from the timestamps of the decode that committed it;
- `shown(w)`: the clock time since which `w` has been on the display without a break, in its committed form.
  Consecutive partial tails are aligned with `difflib.SequenceMatcher` on normalized text, so a word keeps its time
  while it persists;
- `committed(w)`: the clock time of the update that committed it.

Metrics per run:
- **partial latency** = `shown(w) − end(w)`: how long after a word is spoken it appears on screen with partial words
  on (the brief's latency to the partial caption); p50 and p95 over words;
- **final latency** = `committed(w) − end(w)`: how long until the word is final; p50 and p95;
- **rewrites per 100 words** = 100 × Σₖ erasedₖ / committed words, where erasedₖ counts the words of display k−1 that
  are not in the longest common prefix of displays k−1 and k; committed words never count;
- **RTF** (real-time factor) = compute seconds (ASR and VAD) / audio seconds;
- **WER and CER**: jiwer, after normalization (Unicode NFC, case-folded, punctuation and symbols removed, hyphens to
  spaces, whitespace collapsed; Polish letters kept);
- **offline WER**: the same model and settings, one decode per clip, as a reference for what streaming costs;
- **language-ID accuracy** (auto mode): the share of utterances whose locked language matches the clip they overlap
  most.

Simulation (`simulate`): audio block `j` arrives at clock time `(j + 1) · block_s`. Each ASR and VAD call is timed
with `time.perf_counter()` (or reports a simulated cost), and that time is added to a virtual clock. When the engine is
idle, the clock jumps to the next arrival; when it was busy, the next step takes every block that arrived meanwhile. A
live run at the same compute speed sees the same arrivals, so the latency matches a live run without waiting in real
time. Measure on a quiet machine with a fixed number of threads.

## 7. Evaluation protocol

- **Data:** FLEURS (`google/fleurs`, revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`, CC BY 4.0), test split,
  `en_us` and `pl_pl`. The fetcher streams `audio/test.tar.gz` and keeps, in archive order, recordings whose sentence
  id is not taken yet and that last at most 20 s, up to 20 per language. `data/fleurs.lock.json` pins file names and
  SHA-256 hashes; a mismatch stops the run.
- **Streams:** per language, the clips joined in lock order with 1.0 s of silence between them; a mixed stream
  alternates English and Polish clips (10 of each) for language detection.
- **Models:** `tiny` and `base` (Systran CTranslate2 conversions, pinned revisions), int8, CPU, 4 threads, beam size
  1, temperature 0 with fallback on repetition only.
- **Variant:** `tiny` on the English stream once more with a 200-character prompt (rule 6).
- **Language:** fixed for the single-language streams, `auto` for the mixed stream.
- **Output:** the section 6 metrics, one row per model and stream, in `docs/results/results.{md,csv,json}` with the
  package version (and the git commit, only when the working tree is clean), the machine details and its load
  average at the start and end of the run (compute time sets the latency, so a busy
  machine shows higher latency).
- **Oracle row:** the scripted ASR on the synthetic demo stream with zero compute shows the latency floor of the
  streaming policy alone. It is labeled "oracle".

## 8. Acceptance tests

| ID | Test | File |
|---|---|---|
| A1 | Chunking: file blocks cover the audio exactly; `simulate` feeds every sample once and never before it arrives; with zero cost each feed is one block | `tests/test_chunking.py` |
| A2 | VAD state machine on scripted probabilities: start with pre-roll, end after `min_silence_s`, short blips dropped, VAD state cleared at utterance ends and after long silence | `tests/test_vad.py` |
| A3 | Silero streaming probabilities equal the batch call (within 1e-4) on speech and on noise | `tests/test_vad.py` |
| A4 | LocalAgreement-2 commits only the common prefix; committed words never change or repeat; overlap with committed words is removed; LocalAgreement-3 waits for three hypotheses | `tests/test_stabilizer.py` |
| A5 | Engine with a stub ASR: final text equals the script; utterance end commits everything; the prompt carries earlier text of the same language; the buffer is cut at sentence ends and stays within `max_buffer_s + min_chunk_s`; `auto` locks the language per utterance | `tests/test_engine.py` |
| A6 | Latency: zero-cost stub, `min_chunk_s` 1.0, LocalAgreement-2: a word ending at 1.3 s is shown at 2.0 s and committed at 3.0 s; with 0.4 s per decode the times include compute and backlog | `tests/test_latency.py` |
| A7 | Rewrite metric on hand-made display sequences | `tests/test_metrics.py` |
| A8 | WER and CER: normalization keeps Polish letters, folds case, drops punctuation; known pairs give known scores | `tests/test_metrics.py` |
| A9 | Captions: wrapping within `max_chars`; SRT and VTT format; cues ordered, non-overlapping, at most 2 lines, at least 1 s where there is room, split at sentence ends and pauses | `tests/test_captions.py` |
| A10 | Server: the page has font size, theme and partial-word controls; the WebSocket sends the state on connect and each update in order; SRT, VTT and TXT routes | `tests/test_server.py` |
| A11 | Accessibility: theme colors meet 7:1, controls 4.5:1; default font at least 40 px; two lines; `42ch` | `tests/test_accessibility.py` |
| A12 | Data: the fetcher applies the selection rule and refuses a SHA-256 mismatch (local tar.gz, offline) | `tests/test_data.py` |
| A13 | The demo runs offline end to end through the server and writes SRT and VTT | `tests/test_demo.py` |
| A14 | The microphone source, with a scripted sounddevice stream, delivers blocks in order | `tests/test_sources.py` |
| A15 | The hallucination filter drops the known credit lines and silence phrases and nothing else; the script filter keeps Latin words (Polish letters included) and drops others; the loop cut trims repeated phrases and leaves ordinary speech alone | `tests/test_asr.py` |
| A16 | Integration with `tiny`: streaming the English and Polish fixture clips stays within the WER thresholds below and close to the offline WER; skipped when the model is not in the local cache | `tests/test_integration.py` |
| A17 | The evaluation records the package version, and the git commit only when the working tree is clean; the results note names them | `tests/test_evaluate.py` |

A16 thresholds: English WER at most 0.30, Polish WER at most 0.60, streaming WER at most offline WER + 0.15.

## 9. Human steps

These run with people, each from a written protocol:
- the live microphone test in a room: `docs/LIVE-MIC-TEST.md`;
- the display check with Deaf and hard-of-hearing users: `docs/DEAF-USER-TESTING.md`.
