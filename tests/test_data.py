"""A12: the FLEURS sample fetcher, run offline against a local copy of the dataset layout."""

from __future__ import annotations

import io
import json
import tarfile
import wave

import numpy as np
import pytest

from live_captions.data import ChecksumError, fetch, load_clips


def wav_bytes(seconds: float, freq: float) -> bytes:
    t = np.arange(int(seconds * 16000)) / 16000
    pcm = (0.2 * np.sin(2 * np.pi * freq * t) * 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(16000)
        f.writeframes(pcm.tobytes())
    return buffer.getvalue()


def make_fleurs(root, code, rows, freq_shift=0.0):
    """rows: (sentence_id, file_name, seconds). Writes test.tsv and audio/test.tar.gz like FLEURS."""
    folder = root / "data" / code
    (folder / "audio").mkdir(parents=True, exist_ok=True)
    lines = []
    for sid, name, seconds in rows:
        raw = f"Sentence number {sid}."
        lines.append(f"{sid}\t{name}\t{raw}\tsentence number {sid}\tx\t{int(seconds * 16000)}\tFEMALE")
    (folder / "test.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with tarfile.open(folder / "audio" / "test.tar.gz", "w:gz") as tar:
        for i, (_, name, seconds) in enumerate(sorted(rows, key=lambda r: r[1])):
            data = wav_bytes(seconds, 200 + 20 * i + freq_shift)
            info = tarfile.TarInfo(f"test/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


ROWS = [
    (1, "a.wav", 3.0),
    (1, "b.wav", 3.0),  # same sentence as a.wav: skipped
    (2, "c.wav", 25.0),  # longer than 20 s: skipped
    (3, "d.wav", 4.0),
    (4, "e.wav", 2.0),
]


def test_selection_rule_and_lock_file(tmp_path):
    make_fleurs(tmp_path / "hub", "en_us", ROWS)
    lock = tmp_path / "lock.json"
    clips = fetch(tmp_path / "out", lock, per_language=2, languages=("en",), base_url=(tmp_path / "hub").as_uri())
    assert [c.file for c in clips] == ["a.wav", "d.wav"]
    assert [c.sentence_id for c in clips] == [1, 3]
    saved = json.loads(lock.read_text())
    assert [c["file"] for c in saved["clips"]] == ["a.wav", "d.wav"]
    assert all(len(c["sha256"]) == 64 for c in saved["clips"])
    assert saved["license"] == "CC BY 4.0"


def test_lock_mismatch_stops_the_fetch(tmp_path):
    make_fleurs(tmp_path / "hub", "en_us", ROWS)
    lock = tmp_path / "lock.json"
    fetch(tmp_path / "out", lock, per_language=2, languages=("en",), base_url=(tmp_path / "hub").as_uri())
    make_fleurs(tmp_path / "hub2", "en_us", ROWS, freq_shift=3.0)  # same names, different audio
    with pytest.raises(ChecksumError):
        fetch(tmp_path / "out2", lock, per_language=2, languages=("en",), base_url=(tmp_path / "hub2").as_uri())


def test_local_files_are_checked_too(tmp_path):
    make_fleurs(tmp_path / "hub", "en_us", ROWS)
    lock, out = tmp_path / "lock.json", tmp_path / "out"
    clips = fetch(out, lock, per_language=2, languages=("en",), base_url=(tmp_path / "hub").as_uri())
    (out / "en" / clips[0].file).write_bytes(b"tampered")
    with pytest.raises(ChecksumError):
        load_clips(out, lock)


def test_load_clips_returns_audio_and_references_in_lock_order(tmp_path):
    make_fleurs(tmp_path / "hub", "en_us", ROWS)
    make_fleurs(tmp_path / "hub", "pl_pl", ROWS)
    lock, out = tmp_path / "lock.json", tmp_path / "out"
    fetch(out, lock, per_language=2, languages=("en", "pl"), base_url=(tmp_path / "hub").as_uri())
    clips = load_clips(out, lock)
    assert [(c.language, c.file) for c in clips] == [
        ("en", "a.wav"),
        ("en", "d.wav"),
        ("pl", "a.wav"),
        ("pl", "d.wav"),
    ]
    assert clips[0].text == "sentence number 1"
    assert clips[1].audio.dtype == np.float32
    assert len(clips[1].audio) == 4 * 16000
