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
