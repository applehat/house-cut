# Subtitles

All embedded text subtitle tracks and sidecar `.srt`/`.vtt` files are
collected (sidecars duplicating an embedded track are skipped). Cues inside cuts are
dropped, cues partly overlapping a cut are clipped, the rest are shifted earlier by
the cut time before them (minus the time of any bridge cards before them). Cleaning
happens on the original timeline, before this shift, so it matches the review's segment times.

## Subtitle files that drift

A subtitle file made for another release can start late or run at another speed: 24 fps times on a 23.976 fps film
are 8 seconds off by the end of two hours. Each track is therefore compared with what Whisper heard and
moved onto the film's clock, by a steady shift and speed, or part by part for another cut of the film. The
render log says how far it was moved. A file that fits is left alone, and so is one that shares too little text with
the film to tell (up to 20 seconds off can be measured).

The clean edition is **one MKV**: the main audio (the default audio track; other audio tracks are kept and
not default), the full clean subtitle track (tagged with its language, titled "Clean", not default, so
subtitles stay off unless chosen), and, when any mute is 1.5 s or longer, a **forced track** "English (muted
lines)" holding just the lines those mutes silence, cleaned the same way and retimed for cuts and bridge
cards, flagged *forced* and *default*. `render --sidecar-subs` (or a non-MKV output) also writes sidecars:
`<name> {edition-Clean}.en.srt` and `<name> {edition-Clean}.en.forced.srt`.

## How Plex picks a forced track

This comes from Plex's own documentation and has not been tested against a Plex server here. With the
account's subtitle mode *Shown with foreign audio* and *Auto-select audio and subtitle tracks* on, Plex shows a
forced subtitle track in the preferred subtitle language **even when the audio is in the preferred language**,
and otherwise shows no subtitles. A sidecar is recognised as forced by `.forced` in its name
(`Movie.en.forced.srt`); an embedded track by its forced flag. Forum reports on embedded forced tracks are
mixed (some clients need the forced flag *and* the default flag, which is why both are set), so if a client
ignores it, use `--sidecar-subs`. With *Always enabled* Plex shows a subtitle track in the preferred language
whenever there is one (which of the two it prefers is not documented); with *Manually selected* nothing is
shown unless you pick a track.

Image-based subtitles (PGS/VobSub) are not read yet: they cannot be cleaned, so they are not carried into the
clean edition, and they are not used for detection. See the [roadmap](https://github.com/applehat/house-cut/blob/main/ROADMAP.md) for the OCR evaluation.

## Which words change

Subtitle text follows your review, so what you read matches what you hear:

* A listed word is changed only if its language segment is set to **mute**. Words you set
  to **keep** stay as they are. Segments are matched to subtitle words by word and time
  (subtitle timing is approximate, so up to 3.5 s apart; the closest segment decides; one
  segment can cover several cues).
* A listed word with **no segment nearby** (for example one Whisper did not hear and the
  subtitle cross-check did not add, or a segment you deleted) is still hidden. This is the
  safe default; add a segment and set it to keep if you want the word shown.
* A manual mute segment hides the subtitle words spoken inside it.
* A muted **crude line** shows the suggested rewrite of the line in the `clean` and `playful` styles, and `[...]` for the
  muted words in the others (see [Crude lines](crude-lines.md)).

## How a muted word looks

The style is set per film in the review screen ("Subtitles for muted words")
or with `render --subtitle-style`; the global default is `CLEANFILTER_SUBTITLE_STYLE`:

| Style | "What the fuck? Shit." becomes |
| --- | --- |
| `stars` (default) | `What the *****? *****.` |
| `clean` | `What the heck? Shoot.` |
| `playful` | `What the french toast? Shiitake.` |
| `remove` | `What the?` (cues left empty are dropped) |

Clean and playful words come from the editable `subtitle-substitutions.txt` in your config
folder (copied there on first start in Docker). Give a base word (`damn = darn`) and the
-s/-ed/-er/-ing/-in' forms are derived (`damned` → `darned`); phrases can include context
words (`what the fuck = what the heck`, `this shit = this stuff`). Words without an entry
fall back to `*****`. In the review panel you can also type custom subtitle text for one
segment.
