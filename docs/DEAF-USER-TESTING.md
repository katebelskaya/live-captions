# Display check with Deaf and hard-of-hearing users

The test suite checks contrast ratios, sizes and layout rules; the people who rely on captions decide whether the
display works for them. This page is the plan for that
session and the checklist to run it.

## Principles

- Deaf and hard-of-hearing testers are the experts. Plan the session with them, not only for them, and pay them for
  their time.
- Ask each person beforehand how they want to take part: sign language interpretation (in Poland, Polish Sign
  Language, PJM; elsewhere the local sign language), written Polish or English, speech with captions, or a mix.
  Answers in sign, writing or speech all count.
- Record nothing on video or audio without written consent; notes are enough. Results carry tester codes (T1, T2,
  ...), never names.
- Test in a room like the real one: a projector or TV at meetup distance, real room light, real background noise.
- Invite a mix of people: native signers, hard-of-hearing people who lipread, late-deafened people, people with low
  vision, and DeafBlind people who use braille displays if they want to join. Different ages; Polish and English
  readers.

## Before the session

- [ ] Agree the date, place and access needs with the testers; book interpreters (two for anything over an hour).
- [ ] Prepare material in both languages: a recording with known text (for example `make data` clips, or a talk
      recorded with the speaker's consent) and a live speaker who switches language at least once.
- [ ] Set up the screen at 3 to 6 m from the seats and check the room light at the time of day of real meetups.
- [ ] Warm-up: `make serve-demo` (synthetic, no model needed).
- [ ] Recording: `uv run live-captions run --input talk.wav --model base --serve`.
- [ ] Live: `uv run live-captions run --input mic --model base --serve` (see [LIVE-MIC-TEST.md](LIVE-MIC-TEST.md)).
- [ ] Print the questions below in plain language; prepare the feedback sheet at the end of this page.

## Tasks and questions

1. **Size.** Start at the default (56 px). Each tester adjusts from their seat until reading is comfortable. Note
   the size and the seat distance.
2. **Theme and glare.** Dark, then light, in the real room light. Which is easier to read? Any glare or halo?
3. **Lines.** Are two rolling lines enough to follow the talk? Would a third line help or distract?
4. **Line length.** At the chosen size, do lines feel too long or too short?
5. **Unconfirmed words.** Show a passage with unconfirmed words on, then off. Can you tell the lighter words apart?
   Do changing words distract you? Do you prefer faster captions that sometimes change, or slower ones that never
   do?
6. **Delay.** Can you connect the captions with the speaker's face, gestures and slides? When does the delay start
   to hurt?
7. **Reading speed.** Does text ever move too fast to read? Where?
8. **Language switch.** Do you notice the PL/EN badge when the speaker changes language? Is it enough?
9. **Errors.** Look at a transcript with recognition errors. Which errors matter most: names, numbers, negations,
   technical terms? Which can you live with?
10. **Connection loss.** Stop the network for a few seconds. Do you notice the "Captions paused" notice? Is it
    clear?
11. **Controls.** Can you change size, theme and unconfirmed words yourself, with a mouse, a keyboard or a phone?
12. **Position.** Captions at the bottom of the slides, on a separate screen, or on your own phone?
13. **Screen readers and braille** (if a DeafBlind tester joins): is the transcript log usable? Too much, too little?
14. **Overall.** Would you use this at a meetup? What is missing: speaker names, sound labels such as [applause],
    something else?

## Feedback sheet (no personal data)

| Tester | Self-described profile (optional) | Seat distance | Size chosen | Theme | Unconfirmed words | Lines | Main comments |
|---|---|---|---|---|---|---|---|
| T1 | | | | | | | |
| T2 | | | | | | | |

## Acceptance bar for this version

Set with the testers at the start of each session:
- most testers read comfortably at the default size, or after three presses at most, from their seat;
- nobody reports glare or contrast problems in the theme they chose;
- everyone notices the connection-loss notice within a few seconds;
- a clear preference about unconfirmed words becomes the default.

## After the session

- Change the defaults (size, theme, unconfirmed words, lines) to what testers chose, and write the reason into
  [ACCESSIBILITY.md](ACCESSIBILITY.md).
- Open an issue for each missing feature they named.
- Share the results and the changes back with the testers.
