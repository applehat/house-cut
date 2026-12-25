# Language and muting

When the film has a full subtitle track, the subtitles are the main record of what is said
(SDH / hearing-impaired tracks are preferred: they are the most complete), and Whisper is the second source.
Every listed word in the subtitles gets a mute unless you set it to keep; listed words Whisper hears that the
subtitles do not have are added too. Wordlist: `config/profanity.txt`, tiered `[tier:strong]`, `moderate`,
`mild` (opt-in), `blasphemy` (phrases like "oh my god", "for god's sake", and bare "jesus" and "christ":
remove those two for religious films). Bare "God" and "Lord" are not listed. `word*` is a prefix wildcard.

## How each word is timed

Subtitles say *what* is said but are timed to the sentence, and a long transcription of a whole film
drifts by up to a few seconds around shouting and music. So each word is timed by a **close pass** over
the few seconds around it, decoded sample-accurately once from the start of the film (main audio track,
full mix and the centre channel): Whisper on short windows ("was the word said here"), forced alignment of
the line's text with a wav2vec2 model ("exactly where are its letters"), and the sound's energy (where
the word dies away). Each mute says how it was timed (`timing` in the review, shown in the segment panel):

| Timing | When | Mute |
| --- | --- | --- |
| `pinned` | the aligner places the word confidently and a Whisper window heard it there | the word, edges refined on the sound, plus 0.2 s each side |
| `bracketed` | the word sits between two neighbouring words the aligner is sure of | everything between those words, plus 0.1 s |
| `steady` | the aligner puts the word in the same spot (within 60 ms) however the window around its line is cut, on both channels | that spot plus 0.25 s each side |
| `line` | none of the above | the whole line with a 0.5 s margin, joined with every place any method put the word, marked "could not pin down the word; muting the line" |
| `approximate` / `unconfirmed` | a word only Whisper heard (no subtitle) | around where Whisper heard it |

The padding was chosen from a hand-checked truth set (see the [measurements](../reference/multipass-report.md)).
Every subtitle word ends up covered by a mute; the analysis records a per-word reconciliation and the number of
subtitle words left without a mute (`close_pass.reconcile.unmuted`, always empty).

## Runs of cursing

Three or more listed words with gaps of 2 s or less, or a line with two or more listed
words whose mutes cover at least half of it, become one *run* segment over the line(s). It quotes the line and
is muted or kept as a whole, and the review panel's **Split into words** turns it back into one segment
per word. When every word is timed and there is speech between them, no run is made: each word is muted on its own. Mutes of 1.5 s or longer (runs and line mutes) are written to a forced subtitle track (see
[Subtitles](subtitles.md)) so a viewer still knows what was said.

## Full and guided mode

`--mode full` (default) also transcribes the whole film with Whisper, which finds listed words
the subtitles leave out; `--mode guided` only listens around the subtitle lines with listed words (faster;
see the [measurements](../reference/multipass-report.md) for what it misses). A film without subtitles always uses the full transcription, and its
words get the same close-pass timing (aligned against what Whisper heard). `--no-close-pass` (or
`CLEANFILTER_CLOSE_PASS=0`) goes back to the previous behaviour: Whisper word times with 0.08 s / 0.40 s
padding (`--pad-before`, `--pad-after`), subtitles as a cross-check. `CLEANFILTER_PROFANITY_MODE` sets the
default mode. `--source subs` is still the fast subtitle-only pass (word times estimated inside each cue).

The aligner model is [`facebook/wav2vec2-large-960h-lv60-self`](https://huggingface.co/facebook/wav2vec2-large-960h-lv60-self)
(Apache-2.0), an ONNX export of 1.26 GB downloaded into the models folder on first use and checked against a
sha256; `CLEANFILTER_ALIGN_MODEL` points to a local copy instead. It runs on the CPU (onnxruntime) and
needs about 2.5 GB of memory while aligning.

## Second pass on the dialogue channel

On a surround soundtrack the speech is in
the front-centre channel and most of the music and effects are not, so a second transcription of the
centre channel alone hears words the full mix hides. `analyze --thorough` (the *Thorough dialogue
pass* selector in the Analyze dialog and in the Auto settings) runs it after the normal pass and adds
every listed word the normal pass did not find within a second. It is **on automatically when the
transcription runs on a GPU** (about 2 minutes extra for a 2-hour film on an RTX 3070 Ti) and off on the CPU, where
it would double the time; `--thorough` / `--no-thorough` (or *On* / *Off* in the dialogs) override that.
Stereo and mono soundtracks have no centre channel and skip the pass with a log line. Each profanity
segment records where it was found (`source`: `whisper`, `centre`, `subtitles`, or `verify` for a word
added by the mute check); the review panel shows it. Not used: vocal separation (Demucs), see the
ROADMAP.

## Analysing a film again

The first analysis saves what it heard and where it placed each word, next to the review
(`<name>.cleanfilter.language.json`). When you analyse the same file again, nothing is transcribed. Words, crude lines
and channel decisions that are the same as before keep what was found for them, and the audio is not opened. After a
change to the word list only the places of the new words are timed. With nothing changed, the mutes come out the same.
`--transcribe-again` (or the option in the Analyze dialog) starts from nothing.
A new analysis replaces the review, including the mutes a repair added to it.

## Checking the mutes

`cleanfilter verify` builds the audio of the clean edition without the video
(the same mute filters the renderer uses; cut ranges are silenced so times stay the original ones),
transcribes it with Whisper, and lists every listed word it can still recognise, with its time and the
segment it belongs to (a *leak*: the mute does not cover the word) or *no segment* (a *miss*: the word was
never listed). Words in segments you set to **keep** are not reported. The result is stored next to the
review (`<name>.cleanfilter.verify.json`). In the review screen, **Check mutes** runs it as a job on the
saved review and lists the findings: each time jumps to that moment, **Widen** extends the mute over the word
and **Add mute** creates a segment for a miss (marked `source: check`). With `--fix` the command does that
itself, listens again around what it changed (up to 3 rounds, `--verify-rounds`), and then to the whole film again; segments it adds are marked `source: verify`. After a
render, the Render dialog's *Check the muted audio afterwards* option (and `render --verify`) runs the same
pass; the count is shown in the Jobs list and stored in the job result, and a failed check never stops the render.
*Repair mutes first* (`--verify-fix`; ticked by default in the Render dialog) fixes the review before encoding:
it opens the audio the analysis kept (or decodes each track once; see [kept film audio](../reference/settings.md#kept-film-audio)), listens to the whole muted film, widens or adds mutes for every listed word
still recognisable, then listens again around what it changed, up to three rounds. One pass over a film misses words
(on one film a second pass heard four the first had not), so it then listens to the whole film again, until a pass hears
nothing or it has done so four times (`--verify-passes`). If the last pass still found words, they are repaired and the
result says there may be more. One pass takes about 10 minutes for a two-hour film with two English tracks on an
RTX 3070 Ti, and about 25 minutes for an 88-minute film with two tracks on a Quadro M4000 (each measured once).
Only the soundtrack that ends up in the clean copy is checked: with the sound setting *original* every kept track, else the
main one. Later passes start at another place in the film, because the same sound cut up the same way gives the same
mistakes. A mute that cuts a word off grows by at most a second on each side.
A later render of the same film listens only around the mutes and kept words that are different since that check, and not at
all when nothing is. It listens to the whole film again when the word list, the speech model, the muting mode or the film
file changed, when a check without repair heard a word, or when the changes cover more than 40% of the film;
`--verify-full` asks for it, and **Check mutes** always does.
On a graphics card the check also listens to every word mute on its own, in short windows. That finds words a
whole-film transcription misses: still in the other speakers, or cut off at the edge. Up close Whisper also guesses
words from the sentence around them, so a hit only counts when it disappears once the spot is made fully silent or
slightly wider. The repair then mutes every channel there, or widens the mute.
A word the whole-film pass reports where the clean sound is silent is not counted as audible: Whisper's word times drift,
and it guesses. Those places are listened to again in a short window, which finds the word if it is really nearby;
otherwise it is only listed as guessed (`guessed` in the result). So a repaired review that is checked again by a
recogniser that hears the same reports 0 and is not changed.
You can keep the review open during a repair. Edits you save meanwhile are kept, and a page that was opened before the
repair takes over its mutes the next time it saves.
The check re-creates the clean audio with the render's filters rather than decoding the finished file, and with several
kept audio tracks it checks each one. The check hears what Whisper hears: a word it cannot recognise may still be
understood by a person, and it is only as good as the wordlist.

## Muting on surround tracks

A surround track has a separate **dialogue channel** (the centre). A mute can silence only that channel, so the
music and effects of the scene play on instead of a hole in the sound, or it can silence everything. For each
mute the app picks one, and the review shows the pick and the reason on the row:

| Pick | When | Reason on the row |
| --- | --- | --- |
| **Mute all** | The word is shouted: the dialogue channel peaks at -21 dBFS or more over its loudest 0.3 s (`CLEANFILTER_LOUD_DB`, 0 switches the rule off). A shout echoes in the other speakers. | *shouted* |
| **Mute all** | A transcription of just the other channels hears a listed word there. | *the word is also in the other speakers* |
| **Mute dialogue** | Everything else. | *normal speech* |

Tap *Mute all*, *Mute dialogue* or *Keep* on the row to change it. Your choice always wins, and the
preview, the mute check and the render all use what the row shows.

**Loud music here** is a tag, not a rule. It marks *Mute dialogue* rows where the other channels are louder than
-12 dB relative to the dialogue (`--centre-threshold`). Such rows used to be muted completely; in the 5.1
film that was measured, the rule fired on 63 of 261 mutes and a transcription heard the word in the other speakers in none
of them. They now start as *Mute dialogue*, and the filter chip lists them so you can check them.

The picks are made at the end of the analysis and stored in the review. A review from an older version gets them
when it is opened, from loudness only; *Check mutes* or the render then listens to the other speakers and switches a row
to *Mute all* if the word is there. The mute check also sets *Mute all* on a word it can still hear.

*Muting on surround tracks* in the review (stored per film) or the Render dialog, or `--mute-mode all`, silences
every channel for the whole film. `CLEANFILTER_DUCK_DB` can turn the other channels down by that many dB during
every *Mute dialogue*; it is off by default because it sounded abrupt. Stereo and mono tracks, and surround
layouts without a centre channel, have no dialogue channel: every mute silences everything there, the review
says so and shows just *Mute* and *Keep*. The stereo downmix in the clean copy is made after the mutes.

## Which audio track is used

A film can carry several soundtracks: a dub listed first, commentary, a stereo
downmix. The analysis and the previews use the film's *main* track: commentary and audio-description tracks
are skipped, then the track in the analysed language with the most channels, a lossless codec and the
higher bit rate wins. A track's language is its tag; when the tag is missing and the file has several tracks,
Whisper's language detection listens to up to seven 30-second samples of that track (it stops after two
agree) and the result is cached in `audio-languages.json` in the config folder, so it happens once per
file. A Deadpool & Wolverine remux lists an untagged Russian dub first (heard as Russian in 5 of 7 samples),
an English TrueHD 7.1 second and an English AC3 5.1 third; the TrueHD track is the main one. The render keeps the main
track first and flagged default, and the other tracks only when they are in the same language *and* line up
with the main track within 0.05 s (cross-correlation), so a differently-cut version of the dialogue is not kept
by mistake. Other-language tracks are dropped (the log says which and why); `--keep-other-audio` (the Render
dialog's option) keeps them. Every kept track is muted, gets its language tag, and the mute check listens to each of them.
