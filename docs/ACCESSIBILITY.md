# Accessibility choices

Captions exist for the people who read them. This page records each display and timing choice, the reason for it,
and how it is checked. The next step puts every default in front of Deaf and hard-of-hearing viewers, with the checklist in [DEAF-USER-TESTING.md](DEAF-USER-TESTING.md).

## Contrast

| Theme | Pair | Colors | Ratio | Target |
|---|---|---|---|---|
| dark | caption text on background | `#FFFFFF` on `#000000` | 21.0:1 | 7:1 |
| dark | unconfirmed words on background | `#C8C8C8` on `#000000` | 12.6:1 | 7:1 |
| dark | controls | `#FFFFFF` on `#1A1A1A` | 17.4:1 | 4.5:1 |
| dark | focus outline | `#FFD400` on `#000000` | 14.7:1 | 3:1 |
| light | caption text on background | `#000000` on `#FFFFFF` | 21.0:1 | 7:1 |
| light | unconfirmed words on background | `#3D3D3D` on `#FFFFFF` | 10.9:1 | 7:1 |
| light | controls | `#000000` on `#EDEDED` | 17.9:1 | 4.5:1 |
| light | focus outline | `#0047AB` on `#FFFFFF` | 8.4:1 | 3:1 |

- Caption text meets WCAG 2.2 AAA (success criterion 1.4.6, 7:1), above the AA minimum, because a projected image in
  a lit room loses much of its contrast.
- Controls meet AA (1.4.3, 4.5:1) and the focus outline meets the 3:1 non-text contrast of 1.4.11.
- `tests/test_accessibility.py` parses `style.css` and fails if any pair drops below its target.
- Dark mode is the default unless the browser asks for light: white on black is the broadcast caption convention
  and glares less on a projector. Light mode is one key (`T`) away for screens in bright rooms.

## Text size, font and layout

- **Large by default.** 56 px, adjustable from 24 to 128 px with `A−`/`A+` or the `-` and `+` keys, and kept per
  browser. A URL can set it for a dedicated screen: `/?size=96&theme=dark&partials=0`.
- **Font.** Atkinson Hyperlegible when it is installed (designed by the Braille Institute for readers with low
  vision), then Verdana, DejaVu Sans and Arial. All are sans-serif with open letter shapes. Semi-bold, because thin
  strokes wash out on projectors.
- **Two rolling lines.** New text enters at the bottom and the older line moves up, as in roll-up broadcast captions
  (CEA-608 uses two to four rows). Two lines keep the reader's eyes in one place while leaving the previous line for
  context.
- **Short lines.** At most 42 characters per line (`--max-line: 42ch`), the upper bound in common subtitle style
  guides for Latin-script languages. Shorter lines mean less eye travel across a wide screen.
- **Left-aligned, ragged right.** Each line starts at the same place, which matters when text keeps moving up.
- **Nothing moves on its own.** No animation, transitions or blinking (the test suite checks the stylesheet), and
  nothing flashes (WCAG 2.3.1).

## Timing: how fast words appear and when they settle

Live captions trade speed for stability. The engine shows a word as soon as one decode hears it ("unconfirmed") and
commits it when two decodes in a row agree (LocalAgreement-2). The results table in the README gives both delays:
partial latency (end of the word to on screen) and final latency (end of the word to final).

- **Unconfirmed words** appear in a second shade. They make captions a second faster, but they can change: the
  "rewrites per 100 words" column counts how many words were taken back. Some readers find changing words
  distracting, so `P` (or the button) hides them; the page then shows committed text only.
- **The difference is subtle on purpose**: unconfirmed words stay at AAA contrast, so they differ from committed text
  by only 1.7:1 (dark) or 1.9:1 (light). The user tests decide whether readers can tell the two apart, and whether they need to.
- **Utterance ends** finalize after half a second of silence (`min_silence_s`), so the last words of a sentence do
  not hang unconfirmed.
- **Caption files** (SRT, WebVTT) for recordings use the audio timestamps, not the live delay: at most two lines of
  42 characters, a new cue after each sentence end or pause of 0.6 s or more, each cue on screen for 1 to 6 seconds
  without overlapping the next.

## Language

Polish and English can alternate in one session. In `auto` mode the language is chosen for each utterance and shown
as a `PL` or `EN` badge, so a reader knows which language the next line is in. Whisper sometimes writes subtitle
credit lines over silence ("Napisy stworzone przez społeczność Amara.org" is a known Polish one); the engine drops
those lines, and the VAD keeps silence from reaching the model at all.

## Screen readers and braille displays

The visual caption box is hidden from assistive technology (`aria-hidden`), because partial words change several
times a second and would flood a screen reader. Committed text goes instead to a polite live region (`role="log"`),
one entry per utterance, which suits DeafBlind readers on refreshable braille displays.

## When something breaks

If the connection to the caption server drops, the page says so in large text ("Captions paused, reconnecting")
instead of silently freezing, and reconnects on its own. A frozen caption screen that looks alive is worse than one
that says it stopped.

## Keyboard

`+`/`-` text size, `T` theme, `P` unconfirmed words, `H` hide the controls, `F` full screen. Every control is a
real button with a visible focus outline.
