# Multi-pass transcription and centre-channel muting: measurements

Film: Deadpool (2016), 1:48:06, TrueHD 7.1 (Atmos) English track (audio stream 0). RTX 3070 Ti Laptop GPU,
whisper.cpp CUDA build b5907, default model `large-v3-turbo` with VAD, default wordlist tiers
(strong, moderate, blasphemy), default padding (0.08 s before, 0.12 s after).
Scripts: `scripts/experiments/multipass.py` and `channels.py` (and `separate_vocals.py`, `review_summary.py`);
raw numbers were written to a scratch folder next to the test library, not to the repository.

How "real" is judged: the film's English subtitles (embedded track 12, 1548 cues) are the nearest thing to
ground truth. A **subtitle hit** is a cue containing a listed word (134 in this film). A **miss** is a
subtitle hit with no baseline hit within 2 s (46 of them). A new hit is **sub-confirmed** when a subtitle
hit lies within 3 s. For new hits that no subtitle explains I read the transcribed sentence around them in the
baseline and in the pass that found them, and decided real / false / unclear from the text only. Nobody
listened to the audio, and a transcript is not the audio, so treat the "real" counts as estimates.

Caveat for every number below: the subtitle cross-check already turns all 46 misses into low-confidence
mute suggestions with *estimated* timing (it did not work on this film until the forced-track fix, see
the end). So an extra pass does not make a missed word appear in the review; it gives it a precise time and
a confidence, and finds words the subtitles do not contain (subtitles omit or soften some profanity, and
song lyrics).

## Summary table

Baseline (a): `large-v3-turbo`, 104 hits, 125 s transcribing (130 s with model load). 16 baseline hits are not
in the subtitles (3 of them below 0.45 confidence).

| Pass | Hits | New vs baseline | Sub-confirmed | Other new: real / false / unclear | Misses recovered (of 46) | Baseline hits lost | Extra time |
|---|---|---|---|---|---|---|---|
| b. mute pass-1 hits and transcribe again (`muted`) | 51 | 3 | 1 | 2 / 0 / 0 | 3 | n/a (muted) | 2 min + ffmpeg mute ~1 min |
| b2. same, re-muting what pass b still hears (`iter2`) | 15 | 3 | 2 | 0 / 0 / 1 | 2 | n/a | 2 min |
| c. `large-v3` on the original audio | 97 | 8 | 2 | 4 / 2 / 0 | 5 | 14 | 5.4 min (2.6x turbo) |
| c. `medium` | 105 | 6 | 2 | 2 / 1 / 1 | 7 | 5 | 3.9 min (1.9x turbo) |
| d. centre channel only (FC), turbo | 111 | 16 | 12 | 2 / 1 / 1 | 17 | 8 | 2 min, plus extracting FC |
| d. Demucs vocal stem (stereo downmix), turbo | 126 | 30 | 19 | 8 / 3 / 0 | 23 | 8 | separation ~8 min, transcribing 4.3 min |
| union centre + vocals | | | | | 27 | | |
| union centre + vocals + large-v3 + medium | | | | | 27 | | |

False hits seen: "Buck" heard as "fuck" (large-v3, twice), song lyric "shoop" heard as "shit" (medium),
"mother for a butt like that" heard as "mother ... fuck" (centre), "Zook a cock" repeated three times (vocal
stem, one cluster). Real finds not in the subtitles include "Motherfucker, you're the world's worst friend"
(19:41), "Fuck it!" (17:26), "Sexy motherfucker" (62:17), "God damn it!" (80:36), and song lyrics with
"ass", "damn", "hell".

"Hits lost" means baseline hits that the pass did not produce within 2 s; most are borderline words
(`hell`, `ass`, `God`) and low-confidence guesses.

## What each idea showed

**b. Mute the hits, transcribe again.** As a way to find missed words it is poor: 3 new hits, 1 real beyond
the subtitles. It is useful for another reason, see (e).

**c. Second model.** `large-v3` finds 5 and `medium` 7 of the 46 misses, with 2 to 3 false hits each, at
2 to 2.6 times the run time. Their union recovers 8. Not worth an option.

**d. Dialogue isolation helps most.** The film's music and effects are what cause the misses: the centre
channel alone recovers 17 of 46 for 2 minutes of GPU time and no new dependency (`ffmpeg -af pan=mono|c0=FC`).
Separating vocals from the stereo downmix with Demucs (htdemucs, MIT licence; torch + demucs, about 2.5 GB
download) recovers 23 and finds the most real words not in the subtitles (8), but it costs about 12
minutes in total and brings a new heavy dependency. The two together recover 27; adding the other models
adds nothing. Both passes also *lose* 8 baseline hits that the mixed-down audio caught, so they should be
unioned with the baseline, never replace it. Not tested: vocal separation of the centre channel only.

**e. Verification pass.** After muting the baseline mutes (and the subtitle-only suggestions), whisper
still recognises a listed word within 1.5 s of a mute in 41 of the 104 baseline mutes (`pad 0.08/0.12`, a
re-measure with the word-duration cap in place gave 44 of 104). In the earlier measurement, for 78% of
those leaked words the audio at the word's own time had at least half its original energy, so the mute
simply missed the word (timing from `-ml 1 -sow` word segments is only about 0.1 to 0.5 s accurate, and in
at least one case the neighbouring word was muted: "the British shitstick" lost "British", kept
"shitstick"). More padding helps but does not fix it:

| Padding (before / after) | Baseline mutes with a listed word still recognised within 1.5 s |
|---|---|
| 0.08 / 0.12 (default) | 44 of 104 |
| 0.25 / 0.25 | 36 of 104 |
| 0.40 / 0.40 | 22 of 104 |

Re-muting what the verification pass still hears converges: 51 hits after the first mute, 15 after
re-muting those, 5 after the third round (each round 2 minutes). Some of what remains may be whisper
hallucinating a word from the context rather than audible leakage, so these are upper bounds. I could not
listen to check.

## Centre-channel-only muting

1. **Layout and what the renderer mutes.** Stream 0 is TrueHD 7.1 (FL FR FC LFE BL BR SL SR). The
   renderer (`render.py`) applies `volume=enable='between(...)':volume=0` to every channel of every audio
   stream in the file. Nothing is channel-aware.
2. **Which channels carry the words.** Transcribing the channel groups separately (same model and
   settings), of the 104 baseline hits: centre alone recognises 95, front left+right (mixed) 9, surrounds
   0. Every word heard in the fronts was also heard in the centre. So the dialogue is in the centre,
   and the surrounds never carry a recognisable listed word in this film. (The centre group also found 22
   further hits not in the baseline.)
3. **Residue.** RMS of the six non-centre full-range channels relative to the centre inside the 104
   segments: median -19 dB, 10th percentile -35 dB, 90th percentile -8 dB, maximum +5 dB. Above -20 dB in
   54 segments, above -12 dB in 24, above -6 dB in 7, above 0 dB in 3 (the non-centre channels are louder
   than the centre). Front left/right alone are median -15 dB, surrounds median -30 dB.
4. **Muting only FC, stereo downmix, 20 segments** (12 evenly spaced, 8 chosen for the highest residue;
   each with 4 s of context; transcribed with the same model, stitched into one file per variant).
   Control (nothing muted): the listed word is recognised in 12 of 20 (the windows are harder than the
   full track: no neighbouring context). FC muted over the exact segment: 11 of 20 still recognised,
   but several of those were also not recognised in the control, which shows the scatter of this test.
   FC muted with 0.5 s extra either side (removes the timing error): **2 of 20** still recognised: 80:28
   "Fuck" and 106:05 "hell". Both are in the highest-residue group (front channels 10 dB louder than the
   centre, i.e. effects or music at that moment, or panned speech).

**Conclusion for centre-only muting.** In this film muting only the centre channel, with padding large
enough to cover the word, removes the word in 18 of 20 sampled segments, and the surround channels never
carry words. It is not safe as the only mute: 3 of 104 segments have more energy outside
the centre than inside it, 7 in total are within 6 dB of it, and music with profane lyrics or an off-screen voice is
exactly where that happens. Because the current mutes already leak ~40% of the time through timing, the
channel question is secondary; fixing timing matters more than which channels are muted. If a
channel-aware mode is ever built, do it as *mute FC always, and also mute the full mix when the
residue measured in that segment is above about -12 dB* (24 of 104 here), or simply keep muting all channels.
Muting only the centre keeps the effects and music of the scene intact, which is the only advantage.


## Close pass: subtitles first, every word timed locally (December 2026)

Films: Deadpool & Wolverine (2024) ("D&W", .m2ts, TrueHD 7.1 = audio stream 1, SDH sidecar, 236 listed words in
the subtitles) and Deadpool (2016) ("DP", .mkv, TrueHD 7.1 = stream 0, embedded SDH track, 141 listed words).
RTX 3070 Ti laptop GPU (shared), whisper.cpp `large-v3-turbo`, aligner on the CPU. Scripts in
`scripts/experiments/` (`closepass_eval.py`, `truth_tool.py`, `truth_view.py`, `subword_cover.py`,
`listen_clips.py`, `pgs_ocr.py`); raw outputs in the scratch folder next to the test library.

### Truth set

`tests/fixtures/truth_words.json`: 49 D&W words (including the first ten minutes, 1:36 "hell", 2:09
"Motherfucker!", shouted words, overlapping speakers, a sung line) and 25 DP words, chosen to include the hard
cases (half of them were line fallbacks in the first version). For each word: the line's text aligned with
wav2vec2 in three differently cut windows on the centre channel and on the mix, Whisper's times, and the
centre-channel energy envelope; I picked the interval by hand (or took the aligner's when all six runs agreed).
Then every interval had to pass a **mute test**: silence it, run Whisper on a 6-8 s window, and the word must
no longer be heard. Where the aligner and the Whisper windows disagreed, both were tested and the one that
removed the word won.

* 73 of the 74 intervals pass the mute test. The 2:09 "Motherfucker!" cannot be tested (Whisper does not hear
  it in a short window even unmuted) and is a hand judgement.
* **The aligner won every disagreement it was stable in.** In 15 of 17 conflicts the mute test sided with the
  aligner (the Whisper-window word time was 0.5 to 2 s off); the two it lost were spans that moved when the
  window was cut differently. This is the basis of the `steady` rung and of raising AGREE_TOL to 1 s.
* The 1:36 "hell": the aligner says 95.84-96.21. Muting from 95.80 leaves "hell" recognisable; from 95.75 it is
  gone (both channels, repeatable). Truth 95.75-96.22. The new mute is 95.64-96.41.
* Limits: the truth comes from the same aligner it judges, checked by the same Whisper the verify pass uses;
  a human listener might still recognise a word Whisper does not. 74 words, two films.

### Padding from the truth set

Aligner word edges against the truth (pinned words): start up to 0.19 s late, end up to 0.16 s early (one
bracketed word 0.20 s). Padding was 0.10 / 0.15; with 0.15 / 0.15 three D&W truth words were still partly
uncovered, with **0.20 / 0.20** (bracket padding 0.10) none. Steady words get 0.25.

### Old vs new

Old = what was muted before: "live" is the D&W review the owner listened to (padding 0.08 / 0.12), "HEAD" is
the current main branch's analysis (0.08 / 0.40, subtitle cross-check). New = this branch, full mode.

| | D&W old live | D&W old HEAD | D&W new | DP old live | DP old HEAD | DP new |
| --- | --- | --- | --- | --- | --- | --- |
| subtitle words with no mute (reconciliation) | | | **0** of 236 | | | **0** of 141 |
| ... by where the close pass located them: no mute | 27 | 56 | 0 (1, see below) | 76 | 19 | 0 |
| ... word partly uncovered | 112 | 47 | 0 | 46 | 47 | 0 |
| truth words with no mute | 9 / 49 | 13 / 49 | **0** | 17 / 25 | 0 / 25 | **0** |
| truth words partly uncovered | 22 / 49 | 7 / 49 | **0** | 7 / 25 | 13 / 25 | **0** |
| excess mute around a truth word, median / worst | 0.27 / 0.86 s | 0.53 / 2.11 s | 0.64 / 9.80 s | 0.66 / 0.66 s | 0.77 / 1.20 s | 0.86 / 9.97 s |
| words still recognisable after muting (verify pass) | 31 | 17 | **5** | 37 | 29 | **8** |

"By where the close pass located them": the old mutes are compared with the word's place found by the new
close pass (the word itself when pinned down, else its line), so this row trusts the new timing; the truth
rows do not. The one D&W word: an end-credits line whose subtitle clock is ~5 s off; the mute is where
Whisper heard the word, not on the mistimed line.

Excess by how the new mute was timed (D&W / DP truth words): pinned 0.40 / 0.49 s median (worst 0.85 s),
steady 0.44 / 0.47 s, bracketed 0.69 / 1.33 s, line fallbacks 5.1 / 4.9 s (worst 9.8 s), runs 2.9 / 9.5 s.
Runs and line mutes are what makes the worst cases long; both get a forced subtitle cue.

### Timings: what decides where each word is muted

| | D&W full | D&W guided | DP full | DP guided |
| --- | --- | --- | --- | --- |
| subtitle words timed to the word (pinned / bracketed / steady) | 196 of 236 | 189 of 236 | 109 of 141 | 106 of 141 |
| muted over the line | 40 | 47 | 32 | 35 |
| runs (words in runs, seconds) | 13 (32 words, 57 s) | 14 (34 words, 57.6 s) | 5 (23 words, 45.5 s) | 7 (23 words, 40.7 s) |

### Modes: full vs guided

* **guided** decodes the audio, runs Whisper on wide windows around the subtitle lines with listed words (for the
  subtitle clock) and the close pass. **full** adds a whole-film transcription of the mix and of the centre
  channel, which also finds listed words the subtitles leave out.
* Run time (GPU shared with other work at times): D&W 919 s full / 596 s guided; DP 616 s full / 375 s guided. Full on D&W: decode 158 s, long pass 148 s, centre channel 150 s, close pass 460 s (366 Whisper windows 125 s, aligner 335 s).
* **Words only full mode finds**: of the Whisper-only words, those the close pass confirmed (pinned or bracketed:
  the aligner placed what Whisper heard, and a close window heard it again) and that do not overlap a subtitle
  word: **DP 11** ("Motherfucker", "Dick", "ass" x2, "cock", "dick", "fucking" x2, "hell" x2, "fuckin'"),
  **D&W 6** ("cunt" x2, "Hell", "fucked" x2, "ass"). Another 15 (DP) and 9 (D&W) were heard once by the long
  pass and not confirmed; they are muted as `approximate` / `unconfirmed` suggestions.
* **Recommendation: keep full as the default** (it finds real words the subtitles do not have, in both
  films); guided is the fast option (1.5x faster on D&W, 1.6x on DP) for films whose subtitles are trusted.
  Films without subtitles always use full.

### Runs and the forced track

Run rule (3+ listed words each within 2 s of the previous mute, or a line with 2+ listed words whose mutes
cover half of it): D&W 13 runs (32 words, 57 s), DP 5 (23 words, 45.5 s). The rule was not tuned beyond checking that the
runs it makes are lines a viewer would hear as one burst; the clips include two. Mutes of 1.5 s or longer go
into the forced track "English (muted lines)" (forced + default flag; full clean track tagged, not default; main
audio default). Checked with ffprobe on a rendered synthetic film (`tests/test_cutplan.py
test_stream_flags`); Plex itself was not available to test.

### Image subtitles (PGS): OCR evaluation

Deadpool (2016) has both an SDH text track and the same subtitles as PGS images, so OCR can be scored against text. `scripts/experiments/pgs_ocr.py` extracts the PGS stream with `ffmpeg -c copy` (no re-encode), parses the `.sup` file itself (segments, palette, RLE bitmaps; timing from the presentation timestamps) and reads each image with RapidOCR (`rapidocr-onnxruntime` 1.4.4, Apache-2.0, ONNX models bundled, CPU).

* First 30 min of DP: 592 images read in 754 s (1.27 s each on a busy CPU; a whole film would take 25-35 min).
* All 589 text cues matched a text cue by time. **Words right: 93.1%** (2660 of 2857); **listed words read: 38 of 41**.
* Typical errors: split or doubled letters ("P ool. De ead", "calledf"), missing spaces ("Ican"); SDH tags come out in capitals ("(GROANS)"). Doubled letters break a word list match more often than they create a false one.
* Verdict: practical, but not built into the app in this branch. 3 of 41 listed words lost is too many to rely on alone; with OCR the subtitle text would be a weaker first source, so the full-mode Whisper pass must stay on for image-only films. Integration is listed in the ROADMAP.

### What is still imperfect

* **Line fallbacks are long.** 40 of 236 D&W words and 32 of 141 DP words are muted over their whole line
  (median 5 s around the word). They are safe, not precise; a viewer loses the rest of the line (the forced
  track shows it). The 2:09 area of D&W is one: "Damn" / "Son of a bitch!" at 1:52-2:02 are line mutes.
* The truth set is 74 words and partly built with the aligner it judges (see above); the verify pass only
  knows what Whisper can recognise.
* Subtitle clock: offsets are estimated from where Whisper heard listed words; in the end credits of D&W the
  estimate is ~5 s off for some lines (the close pass's windows are wide enough to find the words anyway).
* The aligner runs on the CPU: about 10 min for D&W. The CUDA provider needs CUDA 13 libraries the app does not
  ship.
* Words the verify pass still recognises after the new mutes: D&W 5 (859 s "shit", 1738 s "bitch", 3654 s and 5230 s "fuck" sit at a mute edge; 1641 s "Damn" has no mute), DP 8 ("prick", "motherfucking", "shit", "hell" at mute edges; "Oh, God!", "Fuck", "Fucking", "motherfucking" at 2368-3731 s with no mute). The ones with no mute are words Whisper hears that neither the subtitles nor the full pass listed at that point; they are left for the verify pass's own fix step.
* Nobody has listened to the clips yet (`cleanfilter-devlib/listen/subs-first/`).

## Recommendations

1. Make a **centre-channel second pass** an option for surround sources ("thorough" analysis): about +2 min
   per film on this GPU, no new dependencies, recovers ~37% of the words the primary pass missed and
   finds words the subtitles lack. Always union with the primary pass.
2. Consider an optional **vocal-separation pass** (Demucs) only if the owner wants the highest recall: about
   +12 min, ~2.5 GB of extra install, and one false-positive cluster in 126 hits. Not as the default.
3. Add a **verification pass after rendering** ("check mutes"): transcribe the *output's* audio and list any
   remaining listed word with its time; with re-muting it converged in 3 rounds. This catches
   timing errors that no detection pass can, and it is the only thing here that protects the children
   from a word the mute clipped. Pair it with larger padding: 0.4 / 0.4 roughly halves the leaks (44 to 22 of 104),
   at the cost of clipping a little more of the neighbouring words.
4. Do **not** add a second model or the mute-and-retranscribe-for-misses pass.

## Bugs found while measuring

* The subtitle cross-check read the embedded FORCED track (1 cue) and found nothing; fixed on
  `applehat/clean-subs` (36a95f5, cherry-picked here). With it, Deadpool (2016) gets 49 subtitle-only
  mute suggestions on top of 104 whisper hits.
* whisper.cpp with `-ml 1 -sow` and VAD reports a word's end as the start of the next speech, so a "word"
  can last minutes and the mute follows it: a 119 s mute at 52:08 ("Fucking") on the 3070 and 134 s on the
  server, 23 s at 1:20:44, and 400 words over 1.5 s. Fixed by capping a word at 0.35 s + 0.1 s per letter
  (`whispercpp.max_word_duration`).
* A Deadpool & Wolverine remux lists an unrelated low-bit-rate 5.1 track as audio stream 0; the real TrueHD 7.1
  English mix is stream 1. Analysis used stream 0 unconditionally; it now picks the main English
  track (`media.pick_audio_stream`).

## What was built (follow-up, December 2026)

The recommendations above were implemented. Numbers below were measured on the same RTX 3070 Ti, with
whisper.cpp `large-v3-turbo`, on Deadpool (2016, 104 baseline mutes) and Deadpool & Wolverine (D&W, 2 h 8 min,
TrueHD 7.1). **Nobody has listened to any of this audio**; everything is "what Whisper still recognises".
"Leak" = a listed word Whisper still hears within 1.5 s of a mute; run-to-run noise is about 5.

### Padding
Leaks on Deadpool (2016) for different (before / after) paddings, whisper.cpp word times:

| before / after (s) | leaks | | before / after (s) | leaks |
|---|---|---|---|---|
| 0.08 / 0.12 (old) | 44, 47 | | 0.25 / 0.25 | 36 |
| 0.40 / 0.12 | 39 | | 0.30 / 0.70 | 15 |
| 0.15 / 0.30 | 32 | | 0.40 / 0.40 | 22 |
| 0.15 / 0.40 | 17 | | 0.50 / 0.50 | 15 |
| 0.20 / 0.40 | 19 | | 0.20 / 0.50 | 15 |
| **0.08 / 0.40 (chosen)** | **7** | | 0.08 / 0.60 | 19 |

The end padding is the lever (0.4 s or more); start padding on its own gave nothing measurable. The cost:
muted seconds 74 to 103 and touched neighbouring words 52 to 152. About 15 leaks is a floor made of new words found, not
padding. Capping the end padding at the next word's start (`pad_end` experiment) made it *worse* (47 and 34
leaks): the gain comes from covering the region after the word, so it was not kept. Whisper's two passes disagree about a word's
start by 0.3 s (p75) and its end by 0.4 s (p75), 0.9 s (p90). **Caveat:** these timings are Whisper's; the
owner found a D&W mute stored at 96.08 to 96.61 that falls after the word "hell", so absolute timing may be worse than the table says (subtitle-first timing is being built separately).

### Thorough pass (second pass on the centre channel)
Deadpool (2016): the centre pass found 111 listed words, 21 new. D&W: 187 words, **30 new** (about 2 to 2.5 minutes when the
GPU is free; 408 s while it was shared). D&W's profanity segments: 241 (178 from the normal pass, 30
from the centre pass, 33 subtitle-only, down from 54 subtitle-only before, so 21 earlier guesses are now heard),
plus 24 + 22 + 4 nudity segments and 2 scene keeps, 293 in all. Default: automatic, on when the transcription
runs on a GPU, off on the CPU. Demucs vocal separation was measured earlier and not added.

### Mute check (`verify`) and repair
| film | mutes checked | recognisable | after `--fix` |
|---|---|---|---|
| Deadpool (2016) | 157 segments | 19 (16 leaks, 3 misses), 331 s | 19, 12, 4 over three checks, 31 changes, 822 s |
| D&W, stream 1, all-channel muting | 239 merged mutes | 15 (12 leaks, 3 misses), 449 s | 15, then 6 (5 leaks, 1 miss) after round 1's 15 fixes; round 3 crashed (see below), so no final number |

Round times were 4 to 5 minutes per check on both films (a check is one full transcription of the clean audio, 2 hours on
D&W; it was 21 minutes when the GPU was shared with another job). The first D&W repair run crashed in whisper.cpp
in round 3 (exit code 0xC0000409, while two other GPU jobs were running), which is why
`verify --fix` saves each round's fixes before the next check runs. Check results are stored in
`<name>.cleanfilter.verify.json`; a render's own check is the same pass on the filters the render uses (it does not decode the
finished file).

A second D&W repair run on the final code was started and stopped after 17 minutes of its first transcription because three GPU jobs were sharing the card (it would have taken about 100 minutes); it is not part of these numbers.

### Centre-aware muting against full muting (the decision)
The question was whether silencing only the centre channel (plus other channels where they carry the word) leaves
more recognisable words than silencing everything. On D&W (same review, same check, stream 1):

| mode | recognisable after the check |
|---|---|
| all channels muted | 15 |
| centre-aware, first plan (level test only, threshold -12 dB) | 26 (16 only in this mode, 5 only with full muting) |
| centre-aware, improved plan (downmix weights, per-window level normalisation, plus the channel-group transcription) | 19 (16 leaks, 3 misses) |

The improved plan marks 79 of 239 mutes (52 by level, 27 because the other channels are heard saying the word) to silence all
channels as well. The level ratio of the leaking mutes ranged from -33 to -7 dB against the centre (median over
all mutes -22.9 dB, 90th percentile -8.4, maximum +36), so no single threshold separates them: catching 13 of the 16 needed
-30 dB, which would silence 174 of 234 mutes and give up most of the advantage. **Decision: the default stays full
muting ("all"); centre-aware is opt-in** (`--mute-mode centre`, per film in the review, per render in the dialog) for owners who prefer to hear the
scene's music and effects, with this measured cost: a few more recognisable words, which Check mutes and `--verify-fix` (it marks
the segment *mute everything*) can find and close. The difference between 15 and 19 is within the run-to-run noise
of the check, but it is not smaller than full muting, so full muting is the safe default.

How much quieter or louder: over the 235 mutes of the clips in `cleanfilter-devlib/listen/`, the bed that centre-aware muting leaves playing is
between -35.6 dB (10th percentile) and -6.2 dB (90th) relative to the original (median -16.8 dB), at -68 to -36 dBFS (median -49.7).
Full muting is silence. 74 of the 235 mutes silence every channel in centre-aware mode, 160 leave the other channels playing. The stereo
downmix of those is *louder* than silence by definition; it is never louder than the original, because only the original's own channels are
kept. The ten ten-second clips (five moments, each muted both ways) are the thing to listen to.

### Audio tracks
D&W track 0 is an **untagged Russian dub** (AC3 5.1, 384 kb/s), track 1 the English TrueHD 7.1 and track 2 an English AC3 5.1
(640 kb/s). Language detection on one mid-film sample called track 0 English once, so it votes over up to seven 30 s samples (ru in 5 of 7, en
in 2 for track 0; en in 2 of 2 for tracks 1 and 2, which stop after two agree). Result: track 1 is the main track, track 2 is kept (it lines up
with track 1), track 0 is dropped from the clean edition unless `--keep-other-audio` is given. The old preview played track 0, the Russian
dub: that explains a reported 0.74 s offset between a preview and an English reference, since the dub's dialogue is cut differently.
Clip audio and video were compared with a decode-from-earlier reference on D&W (starts at 90, 92 and 125 s): lag 0.000 s for the audio; the first frames of a
plain fast-seek clip on this open-GOP remux are broken, so clips now decode from 12 s earlier and trim.

### Not verified
* Nobody has listened to the audio, the clips, or a rendered clean edition; every statement above is what Whisper recognises.
* Centre-aware muting was checked on one 7.1 film. The preview of the centre mode skips the channel-group transcription.
* The render's own check re-simulates the filters; it does not decode the output file. A full render of D&W with `--verify` was not run on the whole film in this work (a synthetic 5.1 file was).
* Mute timing itself (Whisper's word times) is not trusted: see the caveat under *Padding*.
* Language detection was run on three tracks of one film plus synthetic files.
