"""A11: the display meets its accessibility targets (SPEC.md section 5)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import live_captions

STATIC = Path(live_captions.__file__).parent / "static"
CSS = (STATIC / "style.css").read_text(encoding="utf-8")
HTML = (STATIC / "index.html").read_text(encoding="utf-8")
JS = (STATIC / "app.js").read_text(encoding="utf-8")


def css_block(selector: str) -> dict[str, str]:
    match = re.search(re.escape(selector) + r"\s*\{([^}]*)\}", CSS)
    assert match, f"no CSS block for {selector}"
    return dict(re.findall(r"(--[\w-]+)\s*:\s*([^;]+);", match.group(1)))


def luminance(hex_color: str) -> float:
    hex_color = hex_color.strip().lstrip("#")
    channels = [int(hex_color[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast(a: str, b: str) -> float:
    hi, lo = sorted([luminance(a), luminance(b)], reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_contrast_helper_matches_known_values():
    assert contrast("#000000", "#FFFFFF") == pytest.approx(21.0)
    assert contrast("#777777", "#FFFFFF") == pytest.approx(4.48, abs=0.01)


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_theme_contrast(theme):
    v = css_block(f'[data-theme="{theme}"]')
    assert contrast(v["--fg"], v["--bg"]) >= 7.0
    assert contrast(v["--partial"], v["--bg"]) >= 7.0
    assert contrast(v["--ui-fg"], v["--ui-bg"]) >= 4.5
    assert contrast(v["--focus"], v["--bg"]) >= 3.0
    assert v["--partial"].lower() != v["--fg"].lower()


def test_defaults_large_text_two_lines_short_lines():
    root = css_block(":root")
    assert int(root["--font-size"].removesuffix("px")) >= 40
    assert root["--lines"].strip() == "2"
    assert root["--max-line"].strip() == "42ch"
    assert re.search(r"DEFAULT_FONT\s*=\s*56\b", JS)
    assert re.search(r"MIN_FONT\s*=\s*24\b", JS)
    assert re.search(r"MAX_FONT\s*=\s*128\b", JS)


def test_text_is_left_aligned_and_nothing_moves():
    assert re.search(r"\.captions\s*\{[^}]*text-align:\s*left", CSS)
    for word in ("@keyframes", "animation", "transition", "blink"):
        assert word not in CSS


def test_screen_readers_get_committed_text_only():
    assert re.search(r'<html[^>]*\blang="', HTML)
    assert re.search(r'role="log"[^>]*aria-live="polite"', HTML)
    assert re.search(r'id="captions"[^>]*aria-hidden="true"', HTML)


def test_connection_loss_is_visible():
    assert "Captions paused" in JS
