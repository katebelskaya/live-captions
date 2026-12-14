"""Evaluation metrics: WER and CER, latency, rewrites, real-time factor, language-ID accuracy."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise

import jiwer
import numpy as np

from live_captions.text import common_prefix_len, normalize
from live_captions.types import CommittedWord


def _pairs(references: Sequence[str], hypotheses: Sequence[str]) -> tuple[list[str], list[str]]:
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses differ in length")
    refs, hyps = [], []
    for r, h in zip(references, hypotheses, strict=True):
        r = normalize(r)
        if r:  # jiwer cannot score an empty reference
            refs.append(r)
            hyps.append(normalize(h))
    return refs, hyps


def wer(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    """Corpus word error rate after `normalize`."""
    refs, hyps = _pairs(references, hypotheses)
    return float(jiwer.wer(refs, hyps)) if refs else 0.0


def cer(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    """Corpus character error rate after `normalize`."""
    refs, hyps = _pairs(references, hypotheses)
    return float(jiwer.cer(refs, hyps)) if refs else 0.0


def erasure(displays: Sequence[Sequence[str]]) -> int:
    """Words taken back from the screen: for consecutive displays, the words of the earlier one that are not in
    the longest common prefix of the two."""
    total = 0
    for before, after in pairwise(displays):
        total += len(before) - common_prefix_len(list(before), list(after))
    return total


def rewrites_per_100(*, erased: int, words: int) -> float:
    return 100.0 * erased / words if words else 0.0


def percentile(values: Sequence[float], q: float) -> float | None:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q)) if len(values) else None


def latency_summary(words: Sequence[CommittedWord]) -> dict[str, float | None]:
    """p50 and p95 of partial latency (end of word to on screen) and final latency (end of word to final)."""
    partial = [w.shown_at - w.end for w in words]
    final = [w.committed_at - w.end for w in words]
    return {
        "partial_p50": percentile(partial, 50),
        "partial_p95": percentile(partial, 95),
        "final_p50": percentile(final, 50),
        "final_p95": percentile(final, 95),
    }


def rtf(*, compute_s: float, audio_s: float) -> float:
    """Real-time factor: compute seconds per second of audio (below 1 keeps up with live speech)."""
    return compute_s / audio_s if audio_s else 0.0


def language_accuracy(
    utterances: Sequence[tuple[float, float, str | None]],
    references: Sequence[tuple[float, float, str]],
) -> float | None:
    """Share of utterances whose language equals the language of the reference span they overlap most."""
    if not utterances:
        return None
    correct = 0
    for start, end, language in utterances:
        best, best_overlap = None, 0.0
        for ref_start, ref_end, ref_language in references:
            overlap = min(end, ref_end) - max(start, ref_start)
            if overlap > best_overlap:
                best, best_overlap = ref_language, overlap
        correct += int(best is not None and best == language)
    return correct / len(utterances)
