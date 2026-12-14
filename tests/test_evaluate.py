"""A17: the evaluation says which code produced its numbers."""

from __future__ import annotations

import shutil
import subprocess
from importlib import metadata

import pytest

from live_captions import __version__
from live_captions.evaluate import code_identity, write_results

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def git(repo, *args: str) -> str:
    command = ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", *args]
    return subprocess.run(command, cwd=repo, capture_output=True, text=True, check=True).stdout.strip()


def test_version_matches_the_package_metadata():
    assert __version__ == metadata.version("live-captions")


def test_outside_a_repository_only_the_version_is_recorded(tmp_path):
    assert code_identity(tmp_path) == {"version": __version__}


@needs_git
def test_commit_is_recorded_only_when_the_tree_is_clean(tmp_path):
    git(tmp_path, "init", "-q")
    (tmp_path / "a.txt").write_text("one\n")
    git(tmp_path, "add", "a.txt")
    git(tmp_path, "commit", "-q", "-m", "one")
    assert code_identity(tmp_path) == {"version": __version__, "commit": git(tmp_path, "rev-parse", "--short", "HEAD")}
    (tmp_path / "a.txt").write_text("two\n")
    assert code_identity(tmp_path) == {"version": __version__}
    git(tmp_path, "checkout", "--", "a.txt")
    (tmp_path / "new.txt").write_text("untracked\n")
    assert code_identity(tmp_path) == {"version": __version__}


def _meta(**identity) -> dict:
    return {
        "date": "2026-12-12",
        **identity,
        "machine": {"cpu": "test CPU", "logical_cpus": 8, "versions": {"faster-whisper": "1", "ctranslate2": "2"}},
        "cpu_threads": 4,
        "load_average": {"start": [0.5], "end": [0.7]},
        "data": {"clips": 40, "audio_s": 376.4, "revision": "70bb2e84b976b7e960aa89f1c648e09c59f894dd"},
    }


def test_results_note_names_the_version_and_the_commit_when_known(tmp_path):
    write_results([], _meta(version="0.1.0"), tmp_path / "a")
    note = (tmp_path / "a" / "results.md").read_text()
    assert "Run on 2026-12-12 with live-captions 0.1.0: test CPU" in note
    assert "commit" not in note
    write_results([], _meta(version="0.1.0", commit="abc1234"), tmp_path / "b")
    assert "with live-captions 0.1.0 (commit abc1234): test CPU" in (tmp_path / "b" / "results.md").read_text()
