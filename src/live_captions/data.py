"""The evaluation sample: a fixed slice of FLEURS (CC BY 4.0), fetched by streaming and pinned by SHA-256.

FLEURS stores each split as one tar.gz per language. The fetcher reads the archive as a stream and stops once it
has what it needs, so a sample of 20 clips per language costs a few megabytes, not the whole 300 MB archive.
"""

from __future__ import annotations

import hashlib
import json
import struct
import tarfile
import urllib.request
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from live_captions.sources import load_audio

FLEURS_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
FLEURS_BASE_URL = f"https://huggingface.co/datasets/google/fleurs/resolve/{FLEURS_REVISION}"
LANGUAGE_CODES = {"en": "en_us", "pl": "pl_pl"}
LICENSE = "CC BY 4.0"


class ChecksumError(RuntimeError):
    """Downloaded or local audio does not match the lock file."""


@dataclass(frozen=True)
class ClipInfo:
    language: str
    file: str
    sentence_id: int
    sha256: str
    duration_s: float


@dataclass(frozen=True)
class Clip:
    language: str
    file: str
    sentence_id: int
    text: str  # FLEURS's normalized transcription: the reference that WER is scored against
    raw_text: str
    audio: np.ndarray

    @property
    def duration_s(self) -> float:
        return len(self.audio) / 16000


@dataclass(frozen=True)
class _Row:
    sentence_id: int
    raw: str
    text: str


def _read_tsv(text: str) -> dict[str, _Row]:
    rows = {}
    for line in text.splitlines():
        cols = line.split("\t")
        if len(cols) >= 4:
            rows[cols[1]] = _Row(int(cols[0]), cols[2], cols[3])
    return rows


def _wav_seconds(data: bytes) -> float:
    """Duration from the RIFF header. FLEURS stores 32-bit float WAV, which the `wave` module cannot read."""
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("not a WAV file")
    pos, byte_rate, size = 12, None, None
    while pos + 8 <= len(data):
        chunk, length = data[pos : pos + 4], struct.unpack("<I", data[pos + 4 : pos + 8])[0]
        if chunk == b"fmt ":
            byte_rate = struct.unpack("<I", data[pos + 16 : pos + 20])[0]
        elif chunk == b"data":
            size = min(length, len(data) - pos - 8)
            break
        pos += 8 + length + (length % 2)
    if not byte_rate or size is None:
        raise ValueError("WAV header without fmt or data chunk")
    return size / byte_rate


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def fetch(
    out_dir: Path,
    lock_path: Path,
    *,
    per_language: int = 20,
    languages: Sequence[str] = ("en", "pl"),
    base_url: str = FLEURS_BASE_URL,
    max_duration_s: float = 20.0,
) -> list[ClipInfo]:
    """Download the sample into `out_dir/<lang>/`.

    Without a lock file, keep (in archive order) clips whose sentence id is new and that last at most
    `max_duration_s`, up to `per_language` each, then write the lock. With a lock file, fetch exactly the locked
    files and stop on any hash mismatch.
    """
    out_dir, lock_path = Path(out_dir), Path(lock_path)
    locked = json.loads(lock_path.read_text(encoding="utf-8")) if lock_path.exists() else None
    infos: list[ClipInfo] = []
    manifest: list[dict] = []
    for language in languages:
        code = LANGUAGE_CODES[language]
        rows = _read_tsv(_get(f"{base_url}/data/{code}/test.tsv").decode("utf-8"))
        wanted = None
        if locked is not None:
            wanted = {c["file"]: c for c in locked["clips"] if c["language"] == language}
        folder = out_dir / language
        folder.mkdir(parents=True, exist_ok=True)
        selected: list[ClipInfo] = []
        taken: set[int] = set()
        url = f"{base_url}/data/{code}/audio/test.tar.gz"
        with (
            urllib.request.urlopen(url, timeout=60) as response,
            tarfile.open(fileobj=response, mode="r|gz") as archive,
        ):
            for member in archive:
                if not member.isfile():
                    continue
                name = member.name.rsplit("/", 1)[-1]
                row = rows.get(name)
                if row is None:
                    continue
                if wanted is not None and name not in wanted:
                    continue
                if wanted is None and row.sentence_id in taken:
                    continue
                handle = archive.extractfile(member)
                if handle is None:
                    continue
                data = handle.read()
                seconds = _wav_seconds(data)
                if wanted is None and seconds > max_duration_s:
                    continue
                info = ClipInfo(language, name, row.sentence_id, _sha256(data), round(seconds, 3))
                if wanted is not None and wanted[name]["sha256"] != info.sha256:
                    raise ChecksumError(f"{language}/{name}: SHA-256 differs from {lock_path}")
                (folder / name).write_bytes(data)
                taken.add(row.sentence_id)
                selected.append(info)
                manifest.append({**asdict(info), "text": row.text, "raw_text": row.raw})
                target = len(wanted) if wanted is not None else per_language
                if len(selected) >= target:
                    break
        if wanted is not None:
            missing = set(wanted) - {c.file for c in selected}
            if missing:
                raise ChecksumError(f"{language}: locked files not found in the archive: {sorted(missing)}")
            order = list(wanted)
            selected.sort(key=lambda c: order.index(c.file))
        infos += selected
    (out_dir / "manifest.json").write_text(
        json.dumps({"clips": manifest}, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    if locked is None:
        lock = {
            "dataset": "google/fleurs",
            "revision": FLEURS_REVISION,
            "split": "test",
            "license": LICENSE,
            "selection": f"archive order, new sentence id, at most {max_duration_s:g} s, {per_language} per language",
            "clips": [asdict(c) for c in infos],
        }
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path.write_text(json.dumps(lock, indent=1) + "\n", encoding="utf-8")
    return infos


def load_clips(out_dir: Path, lock_path: Path) -> list[Clip]:
    """The locked clips with audio and reference text, in lock order; every file is checked against its hash."""
    out_dir = Path(out_dir)
    lock = json.loads(Path(lock_path).read_text(encoding="utf-8"))
    texts = {
        (c["language"], c["file"]): c
        for c in json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))["clips"]
    }
    clips = []
    for c in lock["clips"]:
        path = out_dir / c["language"] / c["file"]
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run `make data`")
        if _sha256(path.read_bytes()) != c["sha256"]:
            raise ChecksumError(f"{path}: SHA-256 differs from the lock file")
        meta = texts[(c["language"], c["file"])]
        clips.append(Clip(c["language"], c["file"], c["sentence_id"], meta["text"], meta["raw_text"], load_audio(path)))
    return clips
