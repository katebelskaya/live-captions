# Repeat run

A second run of `make eval` on the same code (live-captions 0.1.0), minutes before the run in [results.md](results.md).

| Mode | Model | Stream (language) | Audio | WER | WER offline | CER | Partial p50 / p95 (s) | Final p50 / p95 (s) | Rewrites per 100 words | RTF | Language ID |
|---|---|---|---|---|---|---|---|---|---|---|---|
| real | tiny | en (set) | 3.5 min | 15.5% | 16.6% | 7.1% | 0.77 / 1.83 | 1.80 / 3.54 | 44 | 0.29 | – |
| real | tiny | en (set, prompt 200 chars) | 3.5 min | 22.3% | 16.6% | 12.7% | 0.78 / 2.52 | 1.80 / 3.84 | 56 | 0.29 | – |
| real | tiny | pl (set) | 3.4 min | 59.7% | 55.7% | 18.8% | 1.08 / 4.33 | 2.33 / 5.17 | 159 | 0.32 | – |
| real | tiny | mixed (auto) | 3.3 min | 41.6% | 38.8% | 16.9% | 0.97 / 4.40 | 1.93 / 5.34 | 122 | 0.34 | 95% |
| real | base | en (set) | 3.5 min | 12.0% | 11.8% | 5.4% | 1.01 / 1.84 | 2.06 / 3.26 | 36 | 0.40 | – |
| real | base | pl (set) | 3.4 min | 49.8% | 38.8% | 15.6% | 1.37 / 3.54 | 2.60 / 5.00 | 108 | 0.48 | – |
| real | base | mixed (auto) | 3.3 min | 29.5% | 24.5% | 11.7% | 1.27 / 3.82 | 2.28 / 5.21 | 80 | 0.55 | 100% |
| oracle | scripted | synthetic demo (auto) | 0.3 min | 0.0% | – | 0.0% | 0.44 / 0.87 | 1.37 / 1.87 | 20 | 0.00 | 100% |

Run on 2026-12-12 with live-captions 0.1.0: 12th Gen Intel(R) Core(TM) i9-12900H, 4 threads for the ASR (1-minute load average 5.6 at the start and 6.6 at the end, out of 20 logical CPUs), faster-whisper 1.2.1, CTranslate2 4.9.2, int8, beam 1. Data: FLEURS test, 40 clips (6.3 min), revision 70bb2e8. Latency is computation-aware simulated real time (SPEC.md section 6). Rows labeled oracle use the scripted ASR on synthetic audio.
