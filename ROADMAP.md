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

### Native Windows GPU analysis (done, December 2026)
- All three stages run on an RTX 3070 Ti under Windows without Docker: whisper.cpp CUDA build (`large-v3-turbo`), NudeNet 640m and SigLIP through onnxruntime-gpu 1.32 (CUDA 13 + cuDNN 9 from pip `nvidia-*` wheels, loaded with `onnxruntime.preload_dlls()`). Setup: `scripts/setup-windows-gpu.ps1`; README section "Running on Windows with an NVIDIA GPU".
- Deadpool (2016), 1:48, scenes on: 48 min total (server: 83 min). Profanity 307 s (server 1067 s), nudity 2246 s with CPU decoding (server 3365 s), scenes 205 s (server 358 s). Same nudity result (10 confirmed / 28 unconfirmed); both real sex-scene cuts found; the 67:23 false cut is review-only/absent.
- Auto hardware decode now tries NVDEC for HEVC/VP9 on Turing+ and AV1 on Ampere+ (Maxwell still uses the CPU).
- The analysis picks the main English audio track (`media.pick_audio_stream`) instead of stream 0; word ends from whisper.cpp VAD segments are capped (a segment end used to stretch over minutes of silence and became a 2-minute mute).
- Multi-pass transcription and centre-channel muting were measured on Deadpool (2016): see `docs/multipass-report.md`. Not built: a centre-channel second pass is the cheapest worthwhile option; a post-render verification pass is recommended.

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
- All audio tracks are processed the same way, and a mute covers every channel of every audio track (nothing is channel-aware).
- Word timing from whisper.cpp word segments is only 0.1 to 0.5 s accurate; about 40% of mutes still leave a listed word recognisable by Whisper (`docs/multipass-report.md`).
