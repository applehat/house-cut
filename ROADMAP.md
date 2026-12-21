# Roadmap and handoff notes

Status as of Dec 20, 2026. This is the source of truth for remaining work, so read it before changing anything.

## Owner preferences (must follow)
- **Review first, then render.** Analysis produces an editable segment list (mute / cut / blur / keep). Rendering happens only after approval.
- **Never modify or delete original media files.** Output is a separate clean edition.
- **Unraid rule:** any container on the Unraid server must be created and managed through the Unraid Docker UI (dockerMan template or Add Container). Never start one with a raw `docker run`. Ask before stopping or restarting any existing container, and never reboot the server (an OS update reboot is pending).
- Ask before large library-wide operations.
- Keep everything local and free (FFmpeg, whisper, NudeNet, CLIP, local models only).
- Filtering taste:
  - Revealing clothing gets blurred.
  - Full nudity gets obscured more heavily, up to a solid box.
  - Sex scenes get skipped, but gently. He dislikes VidAngel-style abrupt cuts that leave him wondering what happened.
  - Crude sexual references are caught at the sentence level. "butt" alone is fine, but a crude sexual sentence mutes the whole sentence and blanks its subtitle.
  - He's fine with nearly all audio being clean, so give him one-click "mute all" per category.
- Build in small, tested increments. Keep CI green and add tests for new behavior.

## Environment
- **Server "tower":** Unraid 7.3.4, ~240 GB RAM, Xeon E5-2620 v4 (no Quick Sync).
  - GPU: NVIDIA Quadro M4000 (Maxwell, sm_52, 8 GB). NVENC h264/hevc works. NVDEC can't decode HEVC, so CPU fallback is automatic.
  - Reachable on the tailnet at `tower.tail704c9d.ts.net` (LAN 192.168.1.30).
- **Container `plex-clean-filter`:**
  - UI: `http://tower.tail704c9d.ts.net:8787`
  - Mounts `/mnt/user/Media` at `/data` (libraries `/data/Movies` and `/data/TV Series`, same as Plex) and `/mnt/user/appdata/cleanfilter` at `/config`.
  - Runs with `--runtime=nvidia`. Autostart is off.
  - Template: `/boot/config/plugins/dockerMan/templates-user/my-plex-clean-filter.xml` (repo copy at `unraid/plex-clean-filter.xml`).
- **Updating the container:** the Unraid GraphQL API at `https://tower.tail704c9d.ts.net/graphql` with header `x-api-key` (a Docker-scoped key; never print it).
  - Mutation: `docker { updateContainer(id: "...") { ... } }`
  - It returns a 504 after 60 s through nginx, but the update continues. Poll `docker { containers { id names state status image } }` for status.
- **Images:**
  - `ghcr.io/applehat/plex-clean-filter:latest` is built by GitHub Actions (CUDA 12.6) and was last deployed at commit 5d0778b.
  - whisper.cpp comes from the prebuilt public image `ghcr.io/applehat/whispercpp-cuda:v1.9.6` (recipe in `docker/whispercpp.Dockerfile`, manual workflow `whispercpp.yml`). This brings CI down to ~4 min, versus ~45 min building CUDA from source.
- **Transcription backend auto-selection:**
  1. faster-whisper/CTranslate2 on GPU (sm_53+ only)
  2. whisper.cpp on CUDA (what the M4000 uses; default model large-v3-turbo)
  3. faster-whisper on CPU
- NudeNet runs through onnxruntime-gpu pinned to 1.20.0, the last release with sm_52 kernels.
- Hardware decode: `CLEANFILTER_HWDECODE=auto|cuda|cpu`.
- **API:** `/api/info`, `/api/library`, `/api/jobs`, `/api/jobs/{id}`, `/api/review/{video_id}`, `POST /api/jobs/analyze`, `POST /api/jobs/render`.
- A `compare-reviews` CLI command diffs two review JSONs.

## Unfinished code
- Branch `wip/review-ui-playback` has ~266 lines of unfinished, untested browser-playback helpers in `src/cleanfilter/web.py` (ffprobe-based codec checks for in-browser playback). This was the start of step 2. Reuse it or discard it.

## Resume order (do one at a time; steps 2–4 touch the same files)

### 1. large-v3-turbo benchmark
- Run an analysis on tower with whisper.cpp CUDA + large-v3-turbo.
- Compare against the medium-on-CPU baseline for "I Know What You Did Last Summer (2025) WEBDL-2160p.mp4" (video_id `61102c1d164e487d`, 6670 s). Baseline: 3456 s, 127 segments (117 mute, 10 blur; 67 whisper hits + 50 subtitle-only).
- Use `compare-reviews`. Report wall time, segment counts, and the notable differences.
- Optional extra benchmark: Deadpool (2016), if it's in the library (check `/api/library` first).

### 2. Review UI redesign
- Big player with a timeline that shows segment markers. Drag a marker's edges to adjust it.
- Queue mode: auto-play each flagged moment with a lead-in. Keys M/B/C/K choose mute/blur/cut/keep, and Enter accepts and moves to the next.
- Bulk actions: accept all high-confidence hits, and group by word.
- One-click "mute all" per category or tier (strong, moderate, blasphemy, mild, crude sentence).
- Nudity thumbnails showing the detected box.
- Live preview of the mute or blur.
- The Review tab, with no title picked, lists pending reviews instead of an empty state.
- Add endpoints and tests as needed. Capture screenshots when done.

### 3. Nudity tiers, crude-sentence filter, clean subtitles
- **Nudity tiers** (from NudeNet covered/exposed classes; defaults adjustable per movie):
  - Revealing (covered breast/buttocks/genitalia; exposed belly optional): light blur on the box.
  - Partial (exposed breast/buttocks; exposed male breast optional): heavy pixelate.
  - Full (exposed genitalia/anus): solid black box. If it lasts several seconds, escalate to the scene treatment (step 4).
- **Crude-sentence filter: done (Dec 21, 2026), experimental, off by default** (`analyze --crude`, Analyze checkbox, `detect-crude`).
  - `src/cleanfilter/crude.py`. Transcript sentences (Whisper words split at . ? ! or pauses) and the fullest English subtitle track's cues are scored; overlapping hits become one segment with transcript timing.
  - Category `crude sentence`, label quotes the line, action mute for the whole span, subtitle becomes `[...]`. Score >= 0.5: mute (confirmed). 0.25 to 0.5: review-only `keep` with `confirmed: false`, like unconfirmed nudity.
  - Listed swear words are softened with the clean substitution map before scoring ("ass" -> "butt", also inside "ass-kicking"); this keeps "butt"-level lines out, as the owner asked.
  - Model comparison on Deadpool (2016), English subtitle track (1,548 cues), CPU, judged by hand:

    | Model | Size | Licence | Time | Result |
    | --- | --- | --- | --- | --- |
    | Detoxify `unbiased-toxic-roberta` (`sexual_explicit`), ONNX int8, softened text | 125 MB | Apache-2.0 | 10-15 s | **chosen.** 16 lines muted, 13 right (precision 0.81). The 3 misses are harmless ("I squeezed this ass into red spandex", "Go get silver balls", "What in the ass?"). On raw text: 24 flagged, 15 right (0.62). |
    | `distilbert-nsfw-text-classifier` (eliasalbouzidi, ONNX port jdp8) | 67 MB | Apache-2.0 (base) | 5 s | 329 lines >= 0.5, fires on any swear word. Unusable. |
    | Zero-shot NLI `nli-deberta-v3-xsmall` ("This is a sexual or crude sexual remark.") | 87 MB | Apache-2.0 | 11 s | 1,413 of 1,548 lines >= 0.5. Unusable. |
    | Qwen2.5-0.5B-Instruct, ONNX int8, yes/no logits | 512 MB | Apache-2.0 | 0.21 s/line (~5 min) | Rated 36 of the first 60 ordinary lines "yes". Unusable. |
    | Qwen2.5-1.5B-Instruct, ONNX int8 | 1.6 GB | Apache-2.0 | 0.47 s/line (~12 min) | "I give you a blow job" 0.04, "Yeah, sir, you called for it" 0.97. Unusable. |

  - Recall is moderate. Of about 20 clearly sexual Deadpool lines, 10 are muted and 3 more appear as review-only ("clown porn", "pure pornography", "sex object"). Missed: euphemisms such as "I spanked it to Bernadette Peters", "sandpaper dildo", "mouth-sexed a can of helium", "hate-fucking", "Hip-deep in hookers".
  - Left to do: measure on more films (transcript and subtitles) before turning it on by default; a larger local LLM could help recall but is too slow on CPU; the fp32 model was not compared with the int8 one.
- **Clean subtitles: done (Dec 21, 2026).** `src/cleanfilter/subclean.py`, `config/subtitle-substitutions.txt`.
  - Subtitle masking now follows the review. A word is cleaned only if its language segment is muted (matched by word and time, 3.5 s tolerance, the closest segment decides, one segment may cover several cues); kept words stay. Manual mutes clean the words inside them; muted crude sentences become `[...]`.
  - Decision: a listed word with no segment nearby is still masked (safe default for children reading along). On Deadpool this catches about 50 words Whisper missed. Part of the cause was fixed: the subtitle cross-check read the FORCED track (1 cue), and now reads a full one, so re-analysing adds those words as segments.
  - Styles, per film in the review JSON (`"subtitles": {"style"}`) and the review screen, with the global default from `CLEANFILTER_SUBTITLE_STYLE`: `stars` (fixed `*****`, default), `clean`, `playful`, `remove`. Per-segment `subtitle_text` override.
  - Substitution map with derived -s/-ed/-er/-ing/-in' forms and context phrases ("this shit" -> "this stuff"). Checked on Deadpool for all four styles. Remaining awkward cases are context-dependent (e.g. "You sadistic fuck!" -> "You sadistic heck!"); add phrases to the map as they come up.

### 4. Sex-scene detection with bridge cards
- **Detection:** CLIP zero-shot on sampled frames, combined with NudeNet hits and audio/subtitle cues over a sliding window, to flag scene blocks rather than scattered frames.
- **Default treatment is a bridge card:**
  - Fade to black, show a short card like "Skipped 0:48: they spend the night together", then fade back.
  - The summary is written by a local LLM from the dialogue and is editable in review.
- **Alternatives:**
  - Trim: cut only the explicit seconds and blur the lead-in and lead-out.
  - Obscure: full-frame heavy blur or dim, keeping the dialogue audio.

### 5. README screenshots
- Capture real screenshots from tower (library, jobs with progress, review screen) and add a short usage walkthrough to the README.

## Later ideas
- NudeNet threshold tuning (320n gives false positives); CLIP as a second opinion.
- Plex auto-scan after render via `PLEX_URL` / `PLEX_TOKEN`.
- Plex integration through Editions or Versions.
- AI voice replacement for muted words: for each mute, rewrite the sentence with a clean substitute, then synthesize it with a local voice-cloning TTS (XTTS / OpenVoice / F5-TTS; check licenses), loudness- and timing-matched and crossfaded in. Needs per-speaker reference audio. Not implemented.

## Known limitations
- NudeNet 320n false positives (robots and props in Tears of Steel). Review-first absorbs this. `--threshold` or `--min-hits 2` reduce it.
- Whisper can miss shouted lines over music. The subtitle cross-check adds them back at confidence 0.4.
- Timing from subtitles alone is estimated.
- Cuts drop chapters, and image-based subtitles can't be retimed.
- Blur and cut outputs are re-encoded, so they're larger and slower than mute-only.
- All audio tracks are processed the same way.
