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
- **Crude-sentence filter:**
  - Score each transcript sentence and subtitle cue with a local text model (Detoxify `sexual_explicit` or a small local LLM on CPU).
  - When a sentence is sexual or crude by meaning, mute the whole sentence span and replace its subtitle with `[…]`.
  - Add a new segment category "crude sentence" that quotes the line.
- **Clean subtitles option:**
  - Swap profanity for clean alternatives ("What the heck?", playful ones like "What the french toast!?") instead of `***`.
  - Editable substitution map, with a per-movie toggle.

### 4. Sex-scene detection with bridge cards
- **Detection:** CLIP zero-shot on sampled frames, combined with NudeNet hits and audio/subtitle cues over a sliding window, to flag scene blocks rather than scattered frames.
- **Bridge cards and gentle cuts: done** (`cutplan.py`, `render.py`, `summary.py`, review panel).
  - Every cut: edges snapped outward to a shot change or dialogue gap within 1 s, cuts under 1.5 s apart merged, dip to black (0.25 s each side) and 0.12 s audio crossfade. Edges on the frame grid so A/V cannot drift.
  - Per-segment `treatment` in the review JSON: `bridge` (default for "sex scene" and cuts of 5 s or more), `plain`, `obscure` (reserved, renders as `bridge`). `card_text` editable in the review panel; "Write summary" calls `POST /api/review/{id}/summary`.
  - Bridge: 0.75 s fade out, card ("Skipped 1:19" + text, 3.5 to 9 s by text length, HDR-safe grey), 0.75 s fade in, silence under the card. Subtitles shift by cut time minus card time.
  - Checked on two Deadpool (2016) excerpts (HDR10 4K, 10 audio tracks, NVENC): output keeps 3840x2160 yuv420p10le, BT.2020/PQ tags and mastering-display metadata, all audio layouts; frame count exact (6741 - 2027 cut + 216 card = 4930); after the card the picture matches the expected source frame exactly and audio cross-correlation shows the same constant offset (-21 ms, the AAC priming that matches the video start) before and after every join; subtitles retimed by the same amount as A/V.
  - Summary model benchmark (ONNX q4 via onnxruntime, greedy, CPU = laptop i7 shared with another job, 8-thread default; GPU = RTX 3070 Ti Laptop with onnxruntime-gpu 1.22):

    | Model (licence, download) | Deadpool 23:21 "year of holidays" card | Deadpool 71:09 "strip club" card | s/card CPU (GPU) |
    |---|---|---|---|
    | Qwen3-4B-Instruct-2507 (Apache-2.0, 4.0 GB) **default** | "Vanessa and Wade celebrate many holidays together, from Halloween to Thanksgiving, with fun messages and jokes." (good) | "Wade and Francis are looking for Vanessa in the crowd..." (place right, wrong friend: it is Weasel) | 10-15 (5-7) |
    | Phi-4-mini-instruct (MIT, 2.8 GB) | "Five mini-lion-bots cuddle on Valentine's Day..." (wrong) | "Wade arrives on stage to greet Vanessa, calling her irony..." (wrong) | 9-10 |
    | Qwen2.5-1.5B-Instruct (Apache-2.0, 1.8 GB) | "Vanessa and Halloween are engaged in a playful argument..." (wrong) | "Wade is stalking a fox, and Francis is on stage." (wrong) | 3-4 |
    | Qwen3-1.7B, SmolLM2-1.7B (Apache-2.0), Gemma-3-1B (Gemma terms) | generic or invented plots ("escape the prison") | | 3-5 |

    1-2B models are not good enough; Qwen3-4B is the smallest that names the right people. In a short excerpt (little dialogue before the cut) even Qwen3-4B guessed names wrongly ("Vanessa and the Defender"), so the card stays a draft the reviewer checks. The prompt gets the film title, character names heard nearby (SDH speaker labels and repeated capitalised words), 4 lines before, the lines inside and 3 after; sound tags and listed words are stripped first; answers with sexual/nudity words or listed words are rejected (plain card instead).
  - Left: `obscure` treatment; a smarter name source (Plex cast metadata) for better cards; chapters are still dropped on cut renders (could be remapped with `cutplan.map_time`); cards are not added as subtitle cues; the blur path (OpenCV pipe) is 8-bit as before.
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
