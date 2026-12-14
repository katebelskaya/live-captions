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

Run on 2026-12-12 with live-captions 0.1.0: 12th Gen Intel(R) Core(TM) i9-12900H, 4 threads for the ASR (1-minute load average 6.6 at the start and 6.8 at the end, out of 20 logical CPUs), faster-whisper 1.2.1, CTranslate2 4.9.2, int8, beam 1. Data: FLEURS test, 40 clips (6.3 min), revision 70bb2e8. Latency is computation-aware simulated real time (SPEC.md section 6). Rows labeled oracle use the scripted ASR on synthetic audio.
