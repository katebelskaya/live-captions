"""LocalAgreement-n: commit the words that the last n hypotheses agree on.

After "Turning Whisper into Real-Time Transcription System" (IJCNLP-AACL 2023, the whisper_streaming project,
arXiv:2307.14743). A word is committed once n consecutive decodes of the growing buffer produce it at the same
position after the committed text. Committed words never change. Each partial word keeps the clock time since
which it has been on screen in its current form, found by aligning consecutive tails.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher

from live_captions.text import word_key
from live_captions.types import Word


@dataclass(frozen=True)
class Pending:
    word: Word
    shown_at: float


class LocalAgreement:
    def __init__(
        self,
        n: int = 2,
        *,
        overlap_words: int = 5,
        time_tolerance_s: float = 0.1,
        overlap_window_s: float = 1.0,
    ) -> None:
        if n < 2:
            raise ValueError("LocalAgreement needs n >= 2")
        self.n = n
        self.overlap_words = overlap_words
        self.time_tolerance_s = time_tolerance_s
        self.overlap_window_s = overlap_window_s
        self.reset()

    def reset(self) -> None:
        """Start a new utterance."""
        self.history: list[list[Pending]] = []  # the n - 1 previous tails a new hypothesis must agree with
        self.committed_in_buffer: list[Word] = []
        self.last_committed_end: float | None = None

    @property
    def tail(self) -> list[Pending]:
        """The partial words on display."""
        return list(self.history[-1]) if self.history else []

    def update(self, hypothesis: Sequence[Word], at: float) -> tuple[list[Pending], list[Pending]]:
        """Take a new hypothesis for the buffer; return (newly committed words, partial words)."""
        new = self._prepare(hypothesis, at)
        committed: list[Pending] = []
        if len(self.history) >= self.n - 1:
            keys = [[word_key(p.word.text) for p in seq] for seq in [*self.history, new]]
            k = 0
            while all(k < len(seq) for seq in keys) and len({seq[k] for seq in keys}) == 1:
                k += 1
            committed = new[:k]
            self.history = [h[k:] for h in self.history]
            new = new[k:]
        self.history = [*self.history, new][-(self.n - 1) :]
        self._record(committed)
        return committed, list(new)

    def finalize(self, hypothesis: Sequence[Word] | None, at: float) -> list[Pending]:
        """End of utterance: commit the final hypothesis (or, without one, the words on display)."""
        final = self.tail if hypothesis is None else self._prepare(hypothesis, at)
        if not final and hypothesis is not None:
            final = self.tail
        self.history = []
        self._record(final)
        return final

    def force_commit(self, keep_last: int) -> list[Pending]:
        """Commit the partial words except the last `keep_last` (used before cutting a long buffer)."""
        tail = self.tail
        if len(tail) <= keep_last:
            return []
        forced = tail[: len(tail) - keep_last]
        self.history = [tail[len(forced) :]]
        self._record(forced)
        return forced

    def forget_before(self, time: float) -> None:
        """The buffer was cut at `time`: committed words that end there are no longer in it."""
        self.committed_in_buffer = [w for w in self.committed_in_buffer if w.end > time + 1e-9]

    def _record(self, committed: Sequence[Pending]) -> None:
        for p in committed:
            self.committed_in_buffer.append(p.word)
            self.last_committed_end = p.word.end

    def _prepare(self, hypothesis: Sequence[Word], at: float) -> list[Pending]:
        words = [w for w in hypothesis if w.text.strip()]
        if self.last_committed_end is not None:
            words = [w for w in words if w.start > self.last_committed_end - self.time_tolerance_s]
            near = words and abs(words[0].start - self.last_committed_end) < self.overlap_window_s
            if near and self.committed_in_buffer:
                done = self.committed_in_buffer
                for i in range(min(self.overlap_words, len(done), len(words)), 0, -1):
                    if [word_key(w.text) for w in done[-i:]] == [word_key(w.text) for w in words[:i]]:
                        words = words[i:]
                        break
        shown = [at] * len(words)
        previous = self.tail
        if previous and words:
            matcher = SequenceMatcher(
                a=[word_key(p.word.text) for p in previous],
                b=[word_key(w.text) for w in words],
                autojunk=False,
            )
            for block in matcher.get_matching_blocks():
                for j in range(block.size):
                    shown[block.b + j] = previous[block.a + j].shown_at
        return [Pending(w, s) for w, s in zip(words, shown, strict=True)]
