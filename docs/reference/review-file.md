# Review file format

The review of a film is a JSON file, `<video>.cleanfilter.json` (schema `cleanfilter-review` v1), next to the film
unless [another folder is set](settings.md#where-reviews-are-kept).

```json
{
  "schema": "cleanfilter-review",
  "version": 1,
  "status": "pending_review",
  "video": {"path": "...", "name": "...", "duration": 734.167, "size": 123, "mtime": 123},
  "created_at": "...", "updated_at": "...", "approved_at": null, "approved_by": null,
  "analysis": { "...detector settings and timings..." },
  "segments": [
    {"id": "s0001", "start": 360.15, "end": 360.59, "action": "mute", "suggested_action": "mute",
     "category": "profanity", "confidence": 0.977, "reason": "moderate language: \"dick.\" (whisper)",
     "label": "dick.", "tier": "moderate"},
    {"id": "s0002", "start": 391.25, "end": 392.75, "action": "blur", "suggested_action": "blur",
     "category": "nudity", "confidence": 0.453, "reason": "nudity: FEMALE_BREAST_EXPOSED ...",
     "samples": [{"t": 392.0, "boxes": [[0.04, 0.12, 0.20, 0.45, "FEMALE_BREAST_EXPOSED", 0.453]]}]},
    {"id": "s0003", "start": 1401.98, "end": 1480.19, "action": "cut", "category": "sex scene",
     "treatment": "bridge", "card_text": "Wade and Vanessa spend a year together.", "card_source": "model:qwen3-4b"}
  ],
  "transcript": [{"start": 1.2, "end": 3.4, "text": "..."}]
}
```

* `status`: `pending_review` or `approved`.
* `action`: `mute`, `cut`, `blur`, `keep` (keep = ignore this detection).
* `suggested_action` keeps what the analyzer proposed, so edits are visible.
* `confidence` 0..1: for speech, how surely the word was timed (`pinned` 0.95, `bracketed` 0.9, `steady` 0.85, a whole
  line 0.6, `unconfirmed` 0.4); without the close pass, Whisper's word probability, 0.4 for "subtitles only" and at most
  0.6 for subtitle-timed hits. NudeNet score for visuals, the judge's score for crude sentences.
* Times are seconds on the original timeline. `samples[].boxes` are normalised 0..1.
* `category` is `profanity`, `nudity`, `sex scene`, `crude sentence` or `manual`. Nudity segments also carry
  `confirmed` (false = seen in too few nearby frames, suggested action `keep`) and `confirm`
  (how many dense frames were checked and how many hit). Crude-sentence segments quote the line
  in `label`; `confirmed: false` marks low-score, review-only suggestions (action `keep`). Their `crude`
  object holds the `score`, `category`, `why`, the `judge`, the `line` with its `cue_span`, and how it was timed
  (`aligned`, `wide`, `line`, or `cue` = subtitle time). `analysis.crude.llm.usage` has the tokens used.
  `muted` is `words` (only the quoted `words` are muted) or `line`, `line_span` is where the whole line is spoken.
  Reviews from earlier versions can also have `clean`, the model's rewrite of the line; it is ignored.
  Unknown extra fields on a segment are preserved when the review is saved from the web UI.
* Profanity segments from the close pass also carry `timing` (`pinned`, `bracketed`, `steady`, `line`,
  `run`, `approximate`, `unconfirmed`), `timing_note` (the sentence shown in the panel), `word_start` /
  `word_end` (the word itself, before padding, when it was pinned down), `line_text` and `cue_span` (the
  subtitle line), `line_mute: true` for a whole-line mute, and for a run `run: true` with `parts` (one entry
  per word, used by *Split into words* and by the subtitle cleaner). `source` is `subtitles` (the word is in
  the subtitles and the close pass timed it), `whisper` (also heard by Whisper), `centre` (heard on the
  centre channel only), `check` / `verify` (added by the mute check).
* `subtitles` (optional, top level): `{"style": "stars" | "clean" | "playful" | "remove"}`,
  how muted words look in this film's subtitles. Missing = the global default.
* `subtitle_text` (optional, per segment): replacement text for this segment's word in the
  subtitles (`""` drops it); for a crude sentence it replaces the whole line.
* `mute_auto` (language mutes on a surround track): what the app picked. `all` (silence every channel, or
  only the dialogue channel), `why` (`shouted`, `heard`, `spoken`), `music` (loud music in the other channels), `listened`
  (the other channels were transcribed) and `at` (the edges it was made for). `mute_all` true / false is the choice made in
  the review, or by the mute check, and wins. `mute_plan` (top level) says which audio track the picks are for and
  whether it has a dialogue channel.
* `treatment` (cuts only): `blank` (black and silent for its length), `bridge`, `plain` or `obscure` (reserved; renders
  as `bridge` for now). Missing = the *Cut scenes* setting: `blank` by default; with `splice`, `bridge` for "sex
  scene" segments and cuts of 5 s or more, otherwise `plain`. `card_text` is the card's sentence(s); empty = "Scene removed.".
* `repairs` (optional): the last mute repairs, each with a number `n`, the time and the segments it changed. A program
  that saves segments it read earlier sends the last `n` it saw as `repair_seen` (`PUT /api/review/{id}`); changes of
  later repairs are then kept.
* `transcript` (optional): Whisper segments, kept for card summaries and to keep cut edges out
  of the middle of a line.
