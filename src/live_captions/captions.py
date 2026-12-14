"""Caption layout and export: line wrapping, cue building, SRT, WebVTT and plain text."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

SENTENCE_END = (".", "?", "!", "…")


class TimedText(Protocol):
    text: str
    start: float
    end: float


@dataclass(frozen=True)
class CueRules:
    max_chars: int = 42
    max_lines: int = 2
    min_duration_s: float = 1.0
    max_duration_s: float = 6.0
    pause_split_s: float = 0.6


@dataclass(frozen=True)
class Cue:
    start: float
    end: float
    lines: tuple[str, ...]


def wrap(text: str, max_chars: int) -> list[str]:
    """Greedy word wrap; a word longer than a line is split."""
    lines: list[str] = []
    current = ""
    for word in text.split():
        for piece in [word[i : i + max_chars] for i in range(0, len(word), max_chars)]:
            if not current:
                current = piece
            elif len(current) + 1 + len(piece) <= max_chars:
                current += " " + piece
            else:
                lines.append(current)
                current = piece
    if current:
        lines.append(current)
    return lines


def balanced_lines(text: str, max_chars: int) -> list[str]:
    """One line if it fits; else the two-line split with the most even lengths (bottom line longer on ties)."""
    if len(text) <= max_chars:
        return [text]
    words = text.split()
    best: tuple[int, int] | None = None
    for i in range(1, len(words)):
        top, bottom = " ".join(words[:i]), " ".join(words[i:])
        if len(top) <= max_chars and len(bottom) <= max_chars:
            score = (abs(len(top) - len(bottom)), 0 if len(bottom) >= len(top) else 1)
            if best is None or score < (best[0], best[1]):
                best = (score[0], score[1])
                split = i
    if best is None:
        return wrap(text, max_chars)
    return [" ".join(words[:split]), " ".join(words[split:])]


def _fits(text: str, rules: CueRules) -> bool:
    return len(wrap(text, rules.max_chars)) <= rules.max_lines


def build_cues(words: Sequence[TimedText], rules: CueRules | None = None) -> list[Cue]:
    """Group timed words into cues (SPEC.md section 5): split after sentence ends, at pauses, before a third line
    and before the cue passes its maximum duration; extend short cues without overlapping the next one."""
    rules = rules or CueRules()
    groups: list[list[TimedText]] = []
    for w in words:
        if groups:
            group = groups[-1]
            previous = group[-1]
            candidate = " ".join([*(x.text for x in group), w.text])
            if (
                previous.text.rstrip().endswith(SENTENCE_END)
                or w.start - previous.end >= rules.pause_split_s
                or not _fits(candidate, rules)
                or w.end - group[0].start > rules.max_duration_s
            ):
                groups.append([w])
                continue
            group.append(w)
        else:
            groups.append([w])

    starts: list[float] = []
    for group in groups:
        starts.append(max(group[0].start, starts[-1] if starts else 0.0))
    cues: list[Cue] = []
    for i, group in enumerate(groups):
        start = starts[i]
        end = max(group[-1].end, start + rules.min_duration_s)
        if i + 1 < len(groups):
            end = min(end, starts[i + 1])
        end = max(end, start)
        text = " ".join(x.text for x in group)
        cues.append(Cue(start, end, tuple(balanced_lines(text, rules.max_chars))))
    return cues


def format_timestamp(seconds: float, sep: str = ",") -> str:
    ms = round(max(0.0, seconds) * 1000)
    hours, rest = divmod(ms, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    secs, ms = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{sep}{ms:03d}"


def to_srt(cues: Iterable[Cue]) -> str:
    blocks = []
    for i, cue in enumerate(cues, start=1):
        timing = f"{format_timestamp(cue.start)} --> {format_timestamp(cue.end)}"
        blocks.append(f"{i}\n{timing}\n" + "\n".join(cue.lines) + "\n")
    return "\n".join(blocks)


def to_vtt(cues: Iterable[Cue]) -> str:
    blocks = []
    for cue in cues:
        timing = f"{format_timestamp(cue.start, '.')} --> {format_timestamp(cue.end, '.')}"
        blocks.append(f"{timing}\n" + "\n".join(cue.lines) + "\n")
    return "WEBVTT\n\n" + "\n".join(blocks)


def transcript_text(words: Iterable) -> str:
    """Plain text, one line per utterance."""
    lines: list[list[str]] = []
    current = None
    for w in words:
        if not lines or w.utterance != current:
            lines.append([])
            current = w.utterance
        lines[-1].append(w.text)
    return "".join(" ".join(line) + "\n" for line in lines)
