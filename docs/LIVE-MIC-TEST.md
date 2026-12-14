# Live microphone test

This test runs the real path from microphone to screen in a room. The automated tests drive the same pipeline from a
scripted sound device, and the evaluation plays files in computation-aware real time.

## Setup

- A laptop running Linux, macOS or Windows directly (WSL usually has no microphone).
- Python 3.12 and uv, then `uv sync --extra mic`. On Debian or Ubuntu, PortAudio too: `sudo apt install libportaudio2`.
- A microphone close to the speaker: a USB or lavalier microphone does far better than a laptop's built-in one, and
  a line feed from the venue's sound desk is best.
- The models: `uv run live-captions model --models tiny,base`.
- Find the input device: `uv run python -m sounddevice`.
- Start: `uv run live-captions run --input mic --model base --language auto --serve`. Add `--device <index>` for a
  given microphone, and `--host 0.0.0.0` to let phones and laptops on the same trusted network open the page.

## Checks

1. **Silence.** Leave the room quiet for two minutes: no caption appears.
2. **Level.** Speak normally at the planned distance: captions appear, in the right language.
3. **Latency by hand.** Say a distinctive word ("pineapple", "parasol") while a second person films the speaker and
   the screen with a phone. From the video, measure the time from the end of the word to its appearance and to its
   final form. Repeat ten times; compare the medians with the partial and final latency in the README table.
4. **Keeping up.** At the end, the terminal prints the real-time factor (RTF). It must stay below 1: above 1, the
   captions fall further behind with every minute.
5. **Language switch.** Alternate Polish and English sentences: the PL/EN badge follows.
6. **Long talk.** Thirty minutes of continuous speech: captions keep up, memory use stays flat (`top`), and the
   exported SRT and VTT files cover the whole talk.
7. **Noise.** Applause, laughter and music between talks: no invented captions; captions resume when speech does.
8. **Two speakers.** A question-and-answer exchange: note what happens when people talk over each other.
9. **Network.** Turn off the viewer's Wi-Fi for a few seconds: the "Captions paused" notice appears, and captions
   resume when the connection returns.
10. **Files.** Open the SRT or VTT export against a recording of the session and check that the cues line up.

## Record

| Date | Room and microphone | Model | Language mode | RTF | Partial latency (median) | Final latency (median) | Issues |
|---|---|---|---|---|---|---|---|
| | | | | | | | |
