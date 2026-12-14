# Data and models

Everything this repository downloads or ships, where it comes from, and its license.

## Datasets

| Dataset | Used for | Source | License | In the repo |
|---|---|---|---|---|
| FLEURS, test split, `en_us` and `pl_pl` | evaluation sample: 20 clips per language, 6.3 minutes in all | [google/fleurs](https://huggingface.co/datasets/google/fleurs) on Hugging Face, revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd` | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | No. `make data` downloads the clips; `data/fleurs.lock.json` pins the file names and SHA-256 hashes. |
| FLEURS, two clips (`en_us/10471564175308895403.wav`, `pl_pl/10382354866123125555.wav`) | test fixtures for the VAD and integration tests | same as above | CC BY 4.0 | Yes: `tests/fixtures/en.wav` and `pl.wav`, converted from 32-bit float to 16-bit PCM WAV. `tests/fixtures/fixtures.json` names the source of each. |
| Synthetic demo audio | `make demo` and the oracle row of the results | generated in `src/live_captions/scripted.py` (harmonic tones timed to a script) | Apache-2.0, with this repository | Generated at run time. |

FLEURS is by Google Research: "FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech", IEEE
Spoken Language Technology Workshop (SLT) 2022, [arXiv:2205.12446](https://arxiv.org/abs/2205.12446). The
recordings are read Wikipedia sentences from the FLoRes benchmark.

The sample is selected by rule, not by hand: in archive order, each recording whose sentence id is not taken yet and
that lasts at most 20 seconds, until 20 per language. The fetcher streams each 300 MB archive and stops after the
clips it needs (about 12 MB per language).

Common Voice (CC0) was the alternative; its downloads need an account, so FLEURS was the choice for a repository
that must run without one.

## Models

| Model | Used for | Source | License | Size |
|---|---|---|---|---|
| Whisper `tiny`, CTranslate2 conversion | speech recognition | [Systran/faster-whisper-tiny](https://huggingface.co/Systran/faster-whisper-tiny), revision `d90ca5fe260221311c53c58e660288d3deb8d356` | MIT | 78 MB |
| Whisper `base`, CTranslate2 conversion | speech recognition | [Systran/faster-whisper-base](https://huggingface.co/Systran/faster-whisper-base), revision `ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66` | MIT | 148 MB |
| Silero VAD v6 (ONNX) | voice activity detection | ships inside the [faster-whisper](https://github.com/SYSTRAN/faster-whisper) wheel (`faster_whisper/assets/silero_vad_v6.onnx`), originally [snakers4/silero-vad](https://github.com/snakers4/silero-vad) | MIT | 1.2 MB |

Whisper is by OpenAI (2022), described in [arXiv:2212.04356](https://arxiv.org/abs/2212.04356); MIT license.

`make test` and `make demo` download nothing. `make model` fetches the two Whisper models into the local Hugging
Face cache; `make data` fetches the FLEURS sample.
