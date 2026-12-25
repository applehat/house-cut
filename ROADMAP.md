# Roadmap and handoff notes

Status as of Dec 24, 2026. This is the source of truth for remaining work, so read it before changing anything.
The first full clean copy (Deadpool & Wolverine) played from Plex on Dec 22; work went on from Dec 23.

## Where things stand (Dec 22, 2026)
- **First film done end to end** on the owner's Windows PC (RTX 3070 Ti): analysis, language-model crude
  pass, review on a phone, mute repair, render to `\\tower\Media\Movies-cleaned`, Plex scan. 56 GB 4K HDR
  remux to 7.3 GB 1080p SDR, 32 minutes of rendering. The owner watched it and asked for the stereo
  mix to become the default (done).
- **Defaults the owner chose** (Dec 21-22, asked one by one): crude lines on; sex-scene detection on; mild
  word tier off; bare "jesus"/"christ" listed, bare "god"/"lord" not; mute repair before render on;
  auto-analysis off until enabled; dialogue-channel muting on surround tracks with a full mute for
  shouted words; cuts blank the picture; picture 1080p SDR; sound stereo (default track) plus 5.1; output
  to the clean library when one is set.
- **How the owner reviews:** he accepts the suggestions and spot-checks, mostly on a phone. Never build
  one-by-one review flows. Ask before changing defaults or starting paid work.
- **Language model:** DeepSeek (`deepseek-flash`) through the Settings card; about $0.20 to $0.29 per film.
  This is the one exception to "local and free", and it is off until a key is entered.
- **Tower** (container `plex-clean-filter`, image `ghcr.io/applehat/plex-clean-filter:latest`) is where House Cut lives.
  Plex sign-in and the language-model key are entered there. Its Quadro M4000 encodes with NVENC but cannot decode HEVC.
- **First film done on tower, Dec 24:** Men in Black II, 88 min, two English 5.1 tracks (DTS, AC3). The file name says
  2160p but it is 1920x1038 SDR HEVC, so a normal render copies the picture; a blanked scene forced an encode for the test.

  | Job | Time |
  | --- | --- |
  | Analysis (Whisper on the GPU) | 47 min: listening 9 + 11, nudity 19, sound 1.5, word timing 3, crude lines 2 |
  | First render | 44 min: sound 4.5, mute check 29, picture (copied from the source) and sound 10 |
  | Full encode, no mute check | 28 min (NVENC, 3.3 times real time) |
  | One mute changed, picture reused | 38 min: mute check 27, picture and sound 10 |
  | Cancelled during the encode | stopped within seconds; the earlier copy was whole (the next render reused its picture) |

- **First 4K HDR film done on tower, Dec 25:** Deadpool (2016), 108 min, 48 GB, HEVC HDR10, analysed again with everything new.
  1080p SDR copy of 5.8 GB, checked by eye against the original (`/frame?clean=true`): colours, 4 blurs, 2 blanked scenes, no
  shift between picture and original from start to end.

  | Job | Time |
  | --- | --- |
  | Analysis | 142 min: sound 11, listening 11 + 11, word timing 13.5, nudity 73 (decoding 4K HEVC on the CPU) + 8, sex scenes 9, crude lines 5 |
  | Mute check, two full passes on the one track that is written | 32 min |
  | Picture and sound | 90 min (27 frames a second; 8.5 before the blur was moved after the scaling) |
  | Render again with nothing changed in the mutes | the check is skipped |

- **Talladega Nights** (Dec 25, 121 min, MPEG-2 1080p, no text subtitles): analysis 74 min, first render 80 min of which the mute
  check 70 (four passes), picture copied. Nudity search: 11 unconfirmed finds, all false (a man in swimming trunks).

  Not tried there: an H.264 source on the GPU route, a spliced cut on a 4K film (still blurs and converts at full size).

## Next up (in the order the owner and I would take them)
1. **Mutes that are longer than the word.** On Deadpool about 20 of 230 mutes silence a whole line or more (up to 11 s)
   because the word could not be placed for certain, or because swearing follows swearing. Safe, but they are what a viewer
   notices most. Ideas: place the word by the words around it on the dialogue channel; end a run at a pause. Never at the
   price of an audible word.
   The mute check of Dec 24 works (tower, Deadpool): it repeats full passes until one hears nothing (at most 4), later renders
   listen only where the review changed. The first try took 2 hours per pass, because it heard all four English tracks
   while one is written, and put the same mute on two places again and again; both fixed on Dec 25.
   On Talladega Nights (no text subtitles, so Whisper is the only witness) it never settled: 13 repairs in four passes, 5 more in
   the next four, about one per pass. Some are misheard ("sock you" as "suck"), some real. More passes do not pay; better
   would be to ask for a second opinion (the aligner, or another window) before muting a word only one late pass heard.
2. **Loudness default.** Built (`loudness.py`: off, clearer, night; off by default). The owner picks by ear with
   `cleanfilter loudness-samples FILM --at 1:02:03`. Then: let Check mutes and the review preview use the chosen
   loudness (a trace of a word in the other channels plays 3 dB, or 5 dB with night, louder than the check hears it).
3. **Owner questions:** is 10 GB right for the kept film audio (`audiocache.py`; it lies in the config folder unless a
   work folder is set)?
4. **GPU picture route for the other cases:** spliced cuts and blur still convert on the CPU; no Quick Sync
   route (its tone-mapping looked far too dark in a test); the Docker image has not run the route, and
   tower's M4000 cannot decode HEVC, so on tower it matters only for H.264 sources.
5. **Language-model pass:** the prompt was tightened on Dec 24 and measured against the hand labels
   (table in `docs/how-it-works/crude-lines.md`; `POST /api/media/{id}/crude-try` tries another wording on a film for 5 to
   10 cents). Left: it misses a few jokes made of clean words, and song lyrics are still a matter of taste. The playful subtitle style
   has no replacement for "Christ". Reasoning tokens are most of the cost; try a non-reasoning model.
6. **Small ones found on the way:** a second kept surround track gets its channel decisions by listening at render time
   and they are not saved (`render.plan_others`); the review and work folders name reviews by file name only, so two
   films with the same file name share one; the stereo mix's limiter lacks `latency=1` (about 5 ms late by design, not
   measured); without whisper.cpp the language detection loads its model for every sample.
7. **Nudity** (parked, see below), nudity tiers (deferred).
8. **Housekeeping for the owner:** rotate the Unraid API key that was pasted in a chat; delete the stray
   empty review file in `\\tower\Media\TV Series\Bluey` (the share was read-only for the tools then).

### Built on Dec 24, 2026 (synthetic material only, see 1)
- **Fast re-renders:** the decoded audio is kept and shared (`audiocache.py`); a render copies the picture of the existing
  clean copy when nothing in it changed (`reuse.py`, records in `clean-copies.json`; raise `PICTURE_FORMAT` when masks
  or card text are drawn differently). The old copy is replaced only by a finished file.
- **Job steps, time left, cancel** (`jobsteps.py`, `jobs.py`). `jobsteps` reads the log lines of the other modules;
  `tests/test_job_log.py` runs the real commands, so a reworded line fails there.
- **Mute repair:** words "heard" where the sound is already silent are no longer repaired every run, quick repeats of a
  word each get a mute, page edits and repairs no longer overwrite each other. The recogniser repeats exactly for the
  same sound, but small changes in noisy sound change its words, so a later run can still find something new.
- **Transcript reuse:** an unchanged re-analysis times no word and opens no audio.
- **Plex:** a render refreshes only the library that holds the copy, or nothing (with a message); a replaced file is
  analysed again. Fake server only. **Reviews** are found for every mix of review and work folder. **Rewrites** are no
  longer asked of the language model. A single cut can be set to a black screen when cuts are removed by default.

## What was learned the hard way (Dec 21-22)
- Render a short excerpt and look at frames and bitrate before a full render. The first full render came
  out at 1.3 Mbit/s for 4K: a spliced video stream carries no frame rate and the encoder's rate control
  collapsed (fixed with `fps=` after the concat).
- Measure where the time goes before a long job. The picture conversion ran on the CPU at 56 fps with an
  RTX card idle; on the card it runs at 208 fps.
- A film with hundreds of mutes builds a filter graph longer than a Windows command line allows
  (`media.filter_complex_args` writes it to a file).
- Fast seeks on open-GOP HEVC / `.m2ts` give corrupt frames and audio that is about 0.7 s off; decode from
  earlier and trim (`frames.py`, the clip endpoint), or decode the whole track once (`closepass.FilmAudio`,
  `verify.AudioCache`).
- Browsers replay cached preview clips; the review page adds `r=<n>` to clip URLs and clean clips are
  sent `no-cache`. Bump `r` when a muting rule changes.
- The dev server and the command line must share one config folder (`CLEANFILTER_CONFIG`), or the saved
  language-model key and Plex sign-in are invisible to one of them.
- Newer ffmpeg builds refuse an expression nested deeper than about 100 levels, and `a+b+c+...` nests one level per term:
  a film with more than about 100 mutes could not be rendered. Join spans with `render._mute_expr` (a balanced tree).
- Copying a stream back out of a finished MKV moves it by the audio priming (23 ms with ffmpeg 6.1), again on every pass.
- Test with the ffmpeg the images ship (Ubuntu's 6.1) as well as a current one.

## Owner preferences (must follow)
- **Review first, then render.** Analysis produces an editable segment list (mute / cut / blur / keep). Rendering happens only after approval.
- **Never modify or delete original media files.** Output is a separate clean edition.
- **Unraid rule:** any container on the Unraid server must be created and managed through the Unraid Docker UI (dockerMan template or Add Container). Never start one with a raw `docker run`. Ask before stopping or restarting any existing container, and never reboot the server (an OS update reboot is pending).
- Ask before large library-wide operations.
- Keep everything local and free (FFmpeg, whisper, NudeNet, CLIP, local models only). One optional exception, off until the owner sets it up: the crude-line pass can send the subtitle text to a language model the owner chose (DeepSeek by default, or a server on the LAN).
- Filtering taste:
  - Revealing clothing gets blurred.
  - Full nudity gets obscured more heavily, up to a solid box.
  - Sex scenes get skipped, but gently. He dislikes VidAngel-style abrupt cuts that leave him wondering what happened.
  - Crude sexual references are caught at the sentence level. "butt" alone is fine, but a crude sexual sentence mutes the whole sentence and blanks its subtitle.
  - He's fine with nearly all audio being clean, so give him one-click "mute all" per category.
- Build in small, tested increments. Keep CI green and add tests for new behavior.

## Environment
- **Server "tower":** Unraid 7.3.4, ~240 GB RAM, Xeon E5-2620 v4 (no Quick Sync).
  - GPU: NVIDIA Quadro M4000 (Maxwell, sm_52, 8 GB). NVENC h264/hevc works. NVDEC can't decode HEVC, so CPU fallback is automatic (on Turing and newer, auto mode uses NVDEC for HEVC/VP9, Ampere+ for AV1).
  - Reachable on the tailnet at `tower.tail704c9d.ts.net` (LAN 192.168.1.30).
- **Container `house-cut`:**
  - UI: `http://tower.tail704c9d.ts.net:8787`
  - Mounts `/mnt/user/Media` at `/data` (libraries `/data/Movies` and `/data/TV Series`, same as Plex) and `/mnt/user/appdata/cleanfilter` at `/config`.
  - Runs with `--runtime=nvidia`. Autostart is off.
  - Template: `/boot/config/plugins/dockerMan/templates-user/my-house-cut.xml` (repo copy at `unraid/house-cut.xml`).
- **Updating the container:** the Unraid GraphQL API at `https://tower.tail704c9d.ts.net/graphql` with header `x-api-key` (a Docker-scoped key; never print it).
  - Mutation: `docker { updateContainer(id: "...") { ... } }`
  - It returns a 504 after 60 s through nginx, but the update continues. Poll `docker { containers { id names state status image } }` for status.
- **Images:**
  - `ghcr.io/applehat/house-cut:latest` is built by GitHub Actions (CUDA 12.6) and was last deployed at commit 0f29701.
  - whisper.cpp comes from the prebuilt public image `ghcr.io/applehat/whispercpp-cuda:v1.9.6` (recipe in `docker/whispercpp.Dockerfile`, manual workflow `whispercpp.yml`). This brings CI down to ~4 min, versus ~45 min building CUDA from source.
- **Transcription backend auto-selection:**
  1. faster-whisper/CTranslate2 on GPU (sm_53+ only)
  2. whisper.cpp on CUDA (what the M4000 uses; default model large-v3-turbo)
  3. faster-whisper on CPU
- NudeNet runs through onnxruntime-gpu pinned to 1.20.0 in the Docker image, the last release with sm_52 kernels (the code calls `onnxruntime.preload_dlls()` only if the installed version has it). The native Windows setup uses a current onnxruntime-gpu.
- Hardware decode: `CLEANFILTER_HWDECODE=auto|cuda|cpu`.
- **API:** `/api/info`, `/api/library`, `/api/jobs`, `/api/jobs/{id}`, `/api/review/{video_id}`, `POST /api/jobs/analyze`, `POST /api/jobs/render`, `GET /api/reviews/pending`, `GET /api/media/{id}/info|stream|clip|frame`, `GET /static/{name}`.
- A `compare-reviews` CLI command diffs two review JSONs.

### Native Windows GPU analysis (done, December 2026)
- All three stages run on an RTX 3070 Ti under Windows without Docker: whisper.cpp CUDA build (`large-v3-turbo`), NudeNet 640m and SigLIP through onnxruntime-gpu 1.32 (CUDA 13 + cuDNN 9 from pip `nvidia-*` wheels, loaded with `onnxruntime.preload_dlls()`). Setup: `scripts/setup-windows-gpu.ps1`; docs page `docs/install/windows.md`.
- Deadpool (2016), 1:48, scenes on: 48 min total (server: 83 min). Profanity 307 s (server 1067 s), nudity 2246 s with CPU decoding (server 3365 s), scenes 205 s (server 358 s). Same nudity result (10 confirmed / 28 unconfirmed); both real sex-scene cuts found; the 67:23 false cut is review-only/absent.
- Auto hardware decode now tries NVDEC for HEVC/VP9 on Turing+ and AV1 on Ampere+ (Maxwell still uses the CPU).
- The analysis picks the main English audio track (`media.pick_audio_stream`) instead of stream 0; word ends from whisper.cpp VAD segments are capped (a segment end used to stretch over minutes of silence and became a 2-minute mute).
- Multi-pass transcription and centre-channel muting were measured on Deadpool (2016): see `docs/reference/multipass-report.md`.

### Thorough analysis, mute check and centre-aware muting (built, December 2026)
Built from the measurements above; numbers in `docs/reference/multipass-report.md` ("What was built").
- **`--thorough`**: second transcription of the centre channel of a surround track, unioned with the main pass, segments carry `source` (`whisper`, `centre`, `subtitles`, `verify`, `check`). On by default when transcription runs on a GPU (+~2 min a film), off on CPU; `--no-thorough` / the Analyze and Auto selectors override it. Stereo and mono skip it with a log line.
- **Padding 0.08 s / 0.40 s** (was 0.08 / 0.12). End padding is what matters; capping it at the next word was tried and is worse.
- **`verify`** command, job kind and **Check mutes** panel; `--verify` after a render (stored in the render job, never blocks), `--verify-fix` repairs the review first (up to 3 rounds). Words under *keep* are not reported.
- **Centre-aware muting** (`render --mute-mode centre`, per film in the review, per render in the dialog): centre channel always, other channels where the word is shouted, where a channel-group transcription hears a listed word, or where the segment is marked `mute_all`. The choice is stored per segment (`mute_auto`, `muteplan.py`) and shown as **Mute all / Mute dialogue / Keep** with the reason; preview, check and render use the same one. Loud music (above -12 dB vs the centre) no longer mutes everything, it is a tag with a filter (owner, Dec 22: on Code 3 the word was in the other channels at 0 of 56 such mutes). Stereo and centre-less tracks are muted fully.
- **Not verified:** nobody has listened to the audio. The ten clips in `cleanfilter-devlib/listen/` exist so the owner can; the verification pass only knows what Whisper can recognise, not what a person can understand.
- **Later options:** Demucs vocal separation as an optional third pass for the highest recall (about +12 min a film, about 2.5 GB of dependencies, one false-positive cluster in 126 hits; measured in the report, deliberately not added); keeping the AAC/AC3 re-encode of a TrueHD track at higher quality or in the source codec; a Jobs-list link from a render's check result to the review's Check mutes list.

### Subtitles-first profanity with a close pass (built, December 2026, branch `applehat/subs-first`)
Numbers in `docs/reference/multipass-report.md` ("Close pass").
- **Subtitles are the main record** when a full subtitle track exists (SDH preferred, forced tracks never), Whisper the second source. Every listed subtitle word gets a mute unless kept; `close_pass.reconcile` lists any subtitle word without one (zero on both test films).
- **Close pass** (`closepass.py`, `align.py`): the main audio decoded once from the start (mix + centre, 16 kHz); per word Whisper on short windows, wav2vec2 CTC alignment of the line (`facebook/wav2vec2-large-960h-lv60-self`, Apache-2.0, 1.26 GB ONNX, sha256-checked download, CPU), energy edges. Timing rungs `pinned` / `bracketed` / `steady` / `line` (fail safe: "could not pin down the word; muting the line"); padding 0.20 / 0.20 chosen from the truth set.
- **Truth set** `tests/fixtures/truth_words.json` (49 D&W + 25 DP words, each interval mute-tested with Whisper).
- **Runs** of dense cursing become one segment over the line(s), with *Split into words* in the review; mutes of 1.5 s or more get a **forced subtitle track** (embedded, forced + default; sidecar `name.en.forced.srt` with `--sidecar-subs`). The clean and forced cues for the preview overlay: `GET /api/review/{id}/subtitles/clean`.
- **Modes**: `full` (default, adds a whole-film transcription: found 11 real extra words on DP, 6 on D&W) and `guided` (only around subtitle lines; 1.5x faster on D&W, 1.6x on DP). `--no-close-pass` keeps the old path.
- **Output**: one MKV with the main audio as default, the full clean track (language-tagged, not default) and the forced track. Verified with ffprobe; Plex behaviour taken from Plex's documentation only.
- **Open**: line fallbacks are still long (median ~5 s around the word, 15-20% of subtitle words); the aligner runs on the CPU (~10 min a film); the run rule was not tuned on more than two films; nobody has listened to the clips in `cleanfilter-devlib/listen/subs-first/`; image subtitles (below).
- **Image subtitles (PGS/VobSub)**: not read yet. Evaluated with RapidOCR (Apache-2.0, ONNX, CPU) and a small `.sup` parser (`scripts/experiments/pgs_ocr.py`): 93% of words and 38 of 41 listed words read right on Deadpool (2016), about 1.3 s per image on the CPU. To build: extract the PGS stream with `ffmpeg -c copy`, OCR it once per film into a cached `.srt`, lowercase SDH tags, and keep the full-mode Whisper pass on for these films. VobSub (DVD) needs its own bitmap parser.

## Unfinished code
- None. The browser-playback helpers that were on `wip/review-ui-playback` were reused for the review redesign (`_probe_streams` / `_browser_playable` in `web.py`, `/api/media/{id}/info`).

## Resume order (steps 1 and 2 are done, step 3 except nudity tiers, step 4 bridge cards; see "Agreed order of remaining work" below for what comes next)

### 1. large-v3-turbo benchmark (done)
- Benchmark on "I Know What You Did Last Summer (2025)" (6670 s), compared with `compare-reviews`:

  | Run | Total | Transcribing | Segments |
  |---|---|---|---|
  | medium on CPU (baseline) | 3456 s | 1406 s | 127 |
  | large-v3-turbo via whisper.cpp on the Quadro M4000 | 2186 s | 530 s | 132 |

  114 segments matched between the two runs, 3 were only in the baseline and 8 only in the turbo run.
- Optional extra benchmark on Deadpool (2016) was done as part of the detection work below.

### 2. Review UI redesign (done)
- Built in `static/review.js` and `static/review.css` (no build step): big player with an overview timeline and a zoomed strip with draggable handles, review queue with M/B/C/K/Enter keys, bulk actions (mute all per tier, blur/cut all per visual category, accept all >= 90 %, reset to suggested), by-word grouping, live preview of mute/blur/cut, pending-reviews list on the Review tab, detection thumbnails with boxes and a full-screen detection viewer with decide-and-next, clip prefetch for the next segments, undo.
- Language segments are mute/keep only; nudity and sex-scene segments are blur/cut/keep. The review screen shows the text a muted word gets in the subtitles; since step 3 the style is chosen per film and the text can be overridden per segment.
- Detections the analyzer could not confirm (`confirmed: false`) were first hidden behind a toggle; since the review-list rework below they are shown in place as *less certain*. Detector-specific segment fields survive a save from the UI.
- Phone layout: card library, stacked review and jobs, bottom-sheet dialogs, deep links (`#review/<id>`, `#jobs`). `tests/test_static_ui.py` guards it.
- New endpoints: `GET /api/reviews/pending`, `GET /api/media/{id}/info` (ffprobe codec check and whether the browser can play the original), `GET /api/media/{id}/frame` (JPEG at time `t`, optionally with a segment's boxes drawn), `GET /static/{name}`.
- `scripts/dev_server.py` runs the app on a synthetic library under `.dev/` for UI work.

### 3. Nudity tiers, crude-sentence filter, clean subtitles (crude-sentence filter and clean subtitles done; nudity tiers deferred)
- **Nudity tiers** (not started, deferred) (from NudeNet covered/exposed classes; defaults adjustable per movie):
  - Revealing (covered breast/buttocks/genitalia; exposed belly optional): light blur on the box.
  - Partial (exposed breast/buttocks; exposed male breast optional): heavy pixelate.
  - Full (exposed genitalia/anus): solid black box. If it lasts several seconds, escalate to the scene treatment (step 4).
- **Crude lines: configurable language model (Dec 21, 2026), on by default** (Analyze, CLI, auto-analysis; `--no-crude`, `--no-llm`).
  - `src/cleanfilter/llm.py`: general OpenAI-compatible client (settings, retries, token usage, DeepSeek balance), reusable by other passes. `src/cleanfilter/crude_llm.py`: the script in overlapping chunks of 100 lines, strict JSON, validated; a refused or cut-off chunk is split. Prompt in `config/crude-prompt.txt`.
  - Flagged lines are timed with the close pass's aligner, one segment per line. Checked on D&W audio (20 lines): silencing the spans left only common words ("to", "and") audible to Whisper; its last line is 8 s later than its subtitle cue.
  - Not configured or failing: the local filter below plus `config/crude-terms.txt`. Against hand labels (`tests/fixtures/crude_labels.json`) it mutes 29 of 78 crude lines in Deadpool and 35 of 89 in D&W, no clean line in either; the classifier alone had 14 and 11. The term list was written after reading both films, so expect less on others.
  - A local Qwen3-4B judge was tried and dropped: 69 of 78 on Deadpool, the film it was tuned on, with 47 of 1,259 clean lines muted, 3 to 4 GB of weights and minutes on a GPU, about an hour estimated on a CPU.
  - Left to do: measure recall, cost and refusals with the real DeepSeek API (`scripts/experiments/crude_eval.py`).
- **Local crude-sentence filter (Dec 21, 2026), now the fallback.**
  - `src/cleanfilter/crude.py`. Scores the fullest English subtitle track, or the Whisper transcript when there is none.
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
- **Clean subtitles: done (Dec 21, 2026).** `src/cleanfilter/subclean.py`, `config/subtitle-substitutions.txt`.
  - Subtitle masking now follows the review. A word is cleaned only if its language segment is muted (matched by word and time, 3.5 s tolerance, the closest segment decides, one segment may cover several cues); kept words stay. Manual mutes clean the words inside them; muted crude sentences become `[...]`.
  - Decision: a listed word with no segment nearby is still masked (safe default for children reading along). On Deadpool this catches about 50 words Whisper missed. Part of the cause was fixed: the subtitle cross-check read the FORCED track (1 cue), and now reads a full one, so re-analysing adds those words as segments.
  - Styles, per film in the review JSON (`"subtitles": {"style"}`) and the review screen, with the global default from `CLEANFILTER_SUBTITLE_STYLE`: `stars` (fixed `*****`, default), `clean`, `playful`, `remove`. Per-segment `subtitle_text` override.
  - Word-list matching no longer turns "he'll" into "hell" (or "she'll" into "shell"): `wordlist.normalize` drops a "'ll" contraction instead of joining it. This affected subtitle masking, Whisper word matching and the bridge-card summary filter alike.
  - Subtitle cleaning runs on the original timeline, then cues are retimed for cuts and bridge-card time (`render.py` passes `cutplan.retime_cuts`; tested in `test_cutplan.TestCleanThenRetime` and the synthetic render).
  - Substitution map with derived -s/-ed/-er/-ing/-in' forms and context phrases ("this shit" -> "this stuff"). Checked on Deadpool for all four styles. Remaining awkward cases are context-dependent (e.g. "You sadistic fuck!" -> "You sadistic heck!"); add phrases to the map as they come up.

### 4. Sex-scene detection with bridge cards (detection and bridge cards done; trim/obscure alternatives open)
- **Detection:** CLIP zero-shot on sampled frames, combined with NudeNet hits and audio/subtitle cues over a sliding window, to flag scene blocks rather than scattered frames.
- **Bridge cards and gentle cuts: done** (`cutplan.py`, `render.py`, `summary.py`, review panel).
  - Every cut: edges snapped outward to a shot change or dialogue gap within 1 s, cuts under 1.5 s apart merged, dip to black (0.25 s each side) and 0.12 s audio crossfade. Edges on the frame grid so A/V cannot drift.
  - Per-segment `treatment` in the review JSON: `bridge` (default for "sex scene" and cuts of 5 s or more), `plain`, `obscure` (reserved, renders as `bridge`). `card_text` editable in the review panel; "Write summary" calls `POST /api/review/{id}/summary`.
  - Bridge: 0.75 s fade out, card ("Skipped 1:19" + text, 3.5 to 9 s by text length, HDR-safe grey), 0.75 s fade in, silence under the card. Subtitles shift by cut time minus card time.
  - Checked on two Deadpool (2016) excerpts (HDR10 4K, 10 audio tracks, NVENC): output keeps 3840x2160 yuv420p10le, BT.2020/PQ tags and mastering-display metadata, all audio layouts; frame count exact (6741 - 2026 cut + 216 card = 4931 after the final edge snapping); after the card the picture matches the expected source frame exactly and audio cross-correlation shows the same constant offset (-21 ms, the AAC priming that matches the video start) before and after every join; subtitles retimed by the same amount as A/V. Re-rendered after merging clean subtitles (style stars): masked words land at the same retimed times (e.g. a cue at 4:28.894 in the source is at 3:13.402 in the output, as expected); the blur excerpt (3222 frames) also has frame offset 0 after every join.
  - Summary model benchmark (ONNX q4 via onnxruntime, greedy, CPU = laptop i7 shared with another job, 8-thread default; GPU = RTX 3070 Ti Laptop with onnxruntime-gpu 1.22):

    | Model (licence, download) | Deadpool 23:21 "year of holidays" card | Deadpool 71:09 "strip club" card | s/card CPU (GPU) |
    |---|---|---|---|
    | Qwen3-4B-Instruct-2507 (Apache-2.0, 4.0 GB) **default** | "Vanessa and Wade celebrate many holidays together, from Halloween to Thanksgiving, with fun messages and jokes." (good) | "Wade and Francis are looking for Vanessa in the crowd..." (place right, wrong friend: it is Weasel) | 10-15 (5-7) |
    | Phi-4-mini-instruct (MIT, 2.8 GB) | "Five mini-lion-bots cuddle on Valentine's Day..." (wrong) | "Wade arrives on stage to greet Vanessa, calling her irony..." (wrong) | 9-10 |
    | Qwen2.5-1.5B-Instruct (Apache-2.0, 1.8 GB) | "Vanessa and Halloween are engaged in a playful argument..." (wrong) | "Wade is stalking a fox, and Francis is on stage." (wrong) | 3-4 |
    | Qwen3-1.7B, SmolLM2-1.7B (Apache-2.0), Gemma-3-1B (Gemma terms) | generic or invented plots ("escape the prison") | | 3-5 |

    1-2B models are not good enough; Qwen3-4B is the smallest that names the right people. In a short excerpt (little dialogue before the cut) even Qwen3-4B guessed names wrongly ("Vanessa and the Defender"), so the card stays a draft the reviewer checks. The prompt gets the film title, character names heard nearby (SDH speaker labels and repeated capitalised words), 4 lines before, the lines inside and 3 after; sound tags and listed words are stripped first; answers with sexual/nudity words or listed words are rejected (plain card instead).
  - **Card accuracy (after the Hollywood/Irony cards):** the model now gets up to 20 lines from 3 min before and 12 lines from 2 min after the cut in marked sections, names only from that text (speaker labels, or capitalised words said twice, once mid-sentence, never lower case), a one-sentence brief, and a grounding check (names, places and content words must be in the dialogue; one retry with the bad words banned; else the plain card). Whole-film Deadpool SDH subtitles, Qwen3-4B on CPU, 5 runs each (greedy, so identical): scene 1 (23:22, holidays montage) "Wade and Vanessa celebrate many holidays and say "I love you" throughout the year." every run (13-15 s per card after loading); scene 2 (71:10, strip club) plain card every run, because both attempts added unsupported details ("spot ... crowd ... rush ... taken", "surprise performance"). Remaining risk: a wrong choice between two names that both appear nearby (e.g. Francis vs Weasel) is not caught.
  - Left: `obscure` treatment; a smarter name source (Plex cast metadata) for better cards; chapters are still dropped on cut renders (could be remapped with `cutplan.map_time`); cards are not added as subtitle cues.
- **HDR on the blur route: done.** FFmpeg blurs the decoded frames (gblur/boxblur/pixelize per segment, enabled only inside it) and overlays them through a soft mask streamed from Python (480 px wide gray, one per frame). The blur render keeps 10-bit, BT.2020/PQ tags and mastering-display metadata identical to the cut-only route (checked on Deadpool excerpt 2 with ffprobe; an unblurred 4K frame is 54 dB PSNR on 10-bit luma against the source, i.e. encode loss only; `test_cutplan.TestBlurKeepsHdr` compares both routes on a synthetic HDR10 clip with MaxCLL). It is also faster (89 s instead of 142 s for the 140 s excerpt), since 4K frames no longer pass through Python. The whole stream is still re-encoded (no smart-render of only the blurred spans); Dolby Vision RPU/EL and HDR10+ are dropped.
- **Alternatives:**
  - Trim: cut only the explicit seconds and blur the lead-in and lead-out.
  - Obscure: full-frame heavy blur or dim, keeping the dialogue audio.

### Review list rework (done)
- Owner feedback on Deadpool & Wolverine: filter chips mixed kinds and word tiers ("Blasphemy" next to "Nudity", so most combinations were empty), "Sex scene 2" showed one row because the other was a hidden "unconfirmed" item, "confirmed / unconfirmed" read like a human check, and the full-screen detection viewer took over the page.
- Filters are now kind first (Language, Nudity, Sex scenes, Crude sentences, Manual; only kinds present), with word tiers and By word only under Language, and *Likely / Less certain* chips only for a kind that has both. Chip counts are computed with the other active filters, so each equals the rows it shows (multi-tier words such as "blasphemy, strong" count under both tiers).
- `confirmed: false` items are shown faded with a "less certain" tag and a plain "why it was flagged" line (from the `confirm` stats or the scene reason); no hidden toggle. The stored fields are unchanged.
- Bulk actions follow the filters (per tier under Language, per kind otherwise, "likely" only when a kind has less certain items; scoped to the chosen kind).
- Thumbnails open a popup of just that frame over the page (Esc / tap to close, page and scroll untouched); the full-screen viewer with its own decide buttons is gone.
- Also: pending-review cards show kinds ("Language 239 · Nudity 50 · Sex scenes 2") instead of mixed tier keys; nudity labels read "Female breast exposed"; rows with a thumbnail no longer squeeze the label to a few letters on desktop; action buttons fill the row.
- Checks: `tests/test_static_ui.py` (count = rows for every chip on a synthetic review, tiers only for Language, no "unconfirmed" text, no full-screen viewer) and `scripts/review_ui_check.js` (Playwright, 390x844 and 1440x900, on a real review).

### 5. README screenshots (done)
- `docs/images/`, taken from the app on a public-domain film (*Night of the Living Dead*, 1968) and two Blender open films.

## Detection work (done)
- **Nudity confirmation.** Each NudeNet hit is re-sampled at 12 fps around it and counts only if the same class appears in at least 5 consecutive dense frames with a consistent box (2 missed frames tolerated). Failures stay in the review as unconfirmed `keep` segments. Per-class thresholds (default `MALE_GENITALIA_EXPOSED=0.55`), blur boxes grown by 25 %, letterbox bars cropped before inference. Tests: `tests/test_nudity_confirm.py`.
- **640m model.** `--nudity-model auto|320n|640m|<path>`; `auto` picks 640m when inference runs on CUDA. `640m.onnx` is downloaded in-app on first use into the models dir with a sha256 check and job-log progress, falls back to 320n with a warning, and `CLEANFILTER_NUDENET_DOWNLOAD=0` disables downloading. Tests: `tests/test_nudity_download.py`.
- **whisper.cpp GPU logging.** Backend init lines are echoed to the job log, a warning is printed when the GPU was requested but not used, and the VAD model's "no GPU found" line no longer counts as a CPU fallback.
- **Scene-level sex-scene detection** (`scenes.py`, `detect-scenes` and `analyze --scenes`, **off by default**). Keyframes only, shot boundaries from the encoder's keyframe cadence, SigLIP base zero-shot scoring against editable prompts (`scene-prompts.txt`), blocks with hysteresis snapped to shot cuts and dialogue gaps, sound tags and nudity hits as weak cues. A cut needs strong evidence (2 or more shots with a frame >= 0.8 and a peak >= 0.9); weaker blocks are unconfirmed `keep` segments with confidence capped at 0.55. Job progress for the stage is shown in the jobs list. Tests: `tests/test_scenes.py`.
- **Results on Deadpool (2016), on the server.** Before: 153 segments, 42 of them nudity, 40 of those false. After: 157 segments; nudity 10 confirmed and 28 unconfirmed (2 of the 10 confirmed are known real, the other 8 not yet checked by hand); scene cuts at 23:21-24:40 and 71:09-71:33, both real. Total 83 min (profanity 1067 s, nudity 3365 s, scenes 358 s).
- **Caveats.** The scene thresholds were tuned on one film, so scene detection stays off by default until more films have been tested. The 8 unchecked confirmed nudity segments were checked by eye on Dec 21: all 8 are false (see "Nudity detection quality").

## Correct frames (done, Dec 21)
- `frames.py` is the one place that turns "frame(s) at time T" into ffmpeg: seek before T (3 s pre-roll on containers without a seek index: .m2ts/.ts/MPEG-PS; none on MKV/MP4), drop frames before T inside the filter graph (`trim`/`fps start_time`, then `setpts`, `-fps_mode passthrough`), scale, tone-map HDR (zscale + hable), and retry once from 8 s back if the frame looks like decoder concealment (`looks_corrupt`). Decode modes: NVDEC with `scale_cuda` (only the small picture is copied back), NVDEC, CPU, each falling back to the next.
- Why: on Deadpool & Wolverine (.m2ts, open-GOP HEVC, start time 600 s) a plain `ffmpeg -ss T -i` lands on frames whose references are missing: 14 of 16 review thumbnails of the "confirmed" nudity hits were grey blocks. With the helper all 16 are clean and tone-mapped.
- Used by: the thumbnail endpoint, preview clips (pre-roll, output `-ss`, tone-map), nudity dense windows and letterbox samples, and `cutplan.probe_shot_bounds`.
- Had the detectors scored corrupt frames? On D&W yes: 30 of 38 dense confirmation windows started with 1-9 garbage frames (up to 0.75 s), and 2 of 12 letterbox samples were garbage. `probe_shot_bounds` was worse: with `-copyts` it returned times 600 s off on .m2ts, and the only "cut" it found was the jump from garbage to the first clean keyframe, so cut-edge snapping never worked on that film. Scene keyframes (`-skip_frame nokey`) were clean (0 of 25 checked). MKV files (Deadpool 2016) were not affected.
- Speed: the 2 fps nudity scan of a 4K HEVC film decodes at about 15x real time with `scale_cuda` and skipping non-reference frames (`-skip_frame noref`), against about 1.4x before (every full 4K frame was copied back from the GPU); CPU decode with tone-mapping is about 3x. One frame from an .m2ts takes about 1.3 s on the CPU (pre-roll decoding), from an MKV about 0.3 s.
- Guard limits: it catches 14 of 14 concealed tone-mapped frames, but also fires on about 1 % of correct frames (overcast grey skies); that only costs a retry.
- Tests: `tests/test_frames.py` (synthetic lossless MPEG-TS with a start offset whose brightness encodes the frame number).

## Nudity detection quality (measured Dec 21; read before trusting the nudity list)
- **The problem.** NudeNet 640m fires at 0.4-0.76 on skin-tight superhero suits (Wolverine's yellow chest panels as FEMALE_BREAST_EXPOSED, red spandex as BUTTOCKS_EXPOSED), eyes and a bald head (FEMALE_GENITALIA_EXPOSED), fingers, hands holding things, bullet casings, boots, a metal arm, bokeh lights and bare male chests. A costume is the same in every frame, so the 12 fps temporal confirmation passes it. Tone-mapping HDR lowers those scores a little (26 of 26 D&W confirmed hits >= 0.45 on raw PQ frames, 16 of 26 tone-mapped) but does not fix it.
- **Second opinion (`nudity.Verifier`, on by default).** Each explicit NudeNet box goes to SigLIP base (already used by `scenes.py`, Apache-2.0) as a square crop of 4x and 6x the box with zero-shot prompts (nude: topless woman, bare breasts, naked buttocks, naked person; other: clothed person, person in a costume, man's bare chest, face, hand, object). Segment score = median over its frames of the best box. >= 0.2 stands; 0.05-0.2 (or one frame >= 0.5) becomes review-only `keep` if it was temporally confirmed; everything else, and borderline unconfirmed hits, is left out of the review and listed under `rejected` in the nudity JSON. `--no-verify`, `--verify-accept`.
- **How it was chosen.** 235 labelled 640m boxes on correctly decoded, tone-mapped frames (48 true: Deadpool 2016 strip club; 187 false: all D&W boxes and Deadpool 2016 outside the club, checked by eye). Per-box AUC: SigLIP with 4x context 0.997, 6x 0.997, 2.5x 0.92, tight crop 0.37-0.65; NudeNet score itself 0.75; 320n agreeing 0.64; a YCrCb skin-pixel test 0.07 (inverted: the club is lit purple, while the yellow suit counts as skin); NudeNet COVERED/FACE boxes overlapping 0.39/0.49. Generic negative prompts did as well as ones fitted to the false hits, so the generic set is used. The labelled set lives outside the repo (film frames, some explicit): `cleanfilter-devlib/scratch/nv/labelled/`, re-measure with `scripts/eval_nudity_verifier.py`.
- **Deadpool & Wolverine (believed to contain no nudity), existing 50 segments re-checked on correct frames.** Before: 22 blur + 4 cut suggested, 24 unconfirmed. After: 0 suggested, 0 review items, 50 rejected (49 below 0.05; the bare-chested tattooed man at 2:00:52 scored 0.11 but was unconfirmed). 300 random frames: NudeNet fired on none at the operating threshold.
- **Deadpool (2016), the 38 nudity segments of the server review re-checked.** Before: 5 cut + 5 blur, 28 unconfirmed. After: cut 71:07-71:15.7 and blur 71:30-71:35.6 (the strip club, real, scores 0.76 and 0.97); review-only 24:29 (sex montage, NudeNet's box is on the faces, 0.37), 26:33 (real bare buttocks, 0.56, was unconfirmed before) and 78:19 (a woman's shoulder in a tank top, 0.06; false, but it was temporally confirmed so it stays as a borderline item); 33 rejected, including all 8 previously unchecked "confirmed" hits: 40:25 metal arm, 43:32 hand with a tool, 52:37 hand with a lighter/match, 54:45 silhouette in fire, 83:00 boots, 96:00 and 96:05 Negasonic's yellow suit (78:19 above). Strip club sampled every 0.5 s from 71:04 to 71:38: NudeNet fires on 17 of 68 frames, the verifier keeps all 16 real ones (71:08.5-71:09.5, 71:10-71:10.5, 71:11-71:12.5, 71:13.5-71:14.5, 71:31-71:31.5, 71:34.5-71:35) and rejects the man's face at 71:23.5.
- **Speed.** About 0.6 s per box on the CPU (two SigLIP crops), much less on a GPU; it only runs on frames with an explicit hit. Re-checking the existing segments on the CPU took 7 min (Deadpool, 186 boxes) and 19 min (D&W, 369 boxes, .m2ts frames are slower to fetch).
- **Still wrong / not done.**
  - All true examples come from one scene (purple-lit strip club). Thresholds need films with other kinds of real nudity (daylight, bedroom, male nudity) before they can be trusted; there is no male-nudity positive at all.
  - NudeNet's recall is unchanged: the 23:21-24:40 sex montage is still found only by scene detection, and frames NudeNet misses are not looked at.
  - Full re-run of both films with the merged code (Dec 21, GPU, tone-mapped, verifier and coverage on; nudity about 10.5 min per film, scenes 3.4 min; results in `cleanfilter-devlib/backup/*-full.json`, not yet installed into the review sidecars). Deadpool & Wolverine: 0 suggested, 1 review-only (2:00:52, false: a scarred bare chest in the credits), 43 rejected. Deadpool (2016): cut 71:06.1-71:15.8 and blur 71:30.6-71:35.4 (both real), review-only 26:33 (real), everything else rejected. Scenes: Deadpool (2016) cuts 23:22-24:40 and 71:09.9-71:33.7 (both real) plus 4 review-only (22:06 real lead-in, 35:25 mild, 72:27 and 72:57 false); D&W 2 review-only (51:22 borderline, 1:51:23 false). Every suggested item was checked by eye.
  - Nudity tiers (covered vs exposed) are still deferred; the verifier only judges exposed classes.

## Blur must not flicker: whole-shot coverage (built Dec 21, `coverage.py`)
- Accepted nudity segments are replaced by the shots that hold their hits, from the first frame of each shot to its last. The shots come from cuts found at half the cut-snapping scene threshold (0.075 on HDR). At 0.15, Deadpool's dark club gave a 20 s "shot" spanning the street, the bar and the stage. Each shot is re-detected at 6 fps. Boxes are united within 0.5 s, joined across longer misses and held to the shot edges; inside the shot, boxes down to 0.6x the threshold count. A shot is blurred whole-frame when tracking is uncertain (hit rate < 0.3, area > 0.35, centre speed > 0.6 frame widths/s) or when it is longer than 30 s. Bridging: gaps <= 3 s always, <= 12 s while covered shots are the majority. Runs get 0.1 s slack at each end, because ffmpeg's scene score lands about a frame after the decoder's first frame of the new shot. Hits within 0.2 s of a cut do not pull in the neighbouring shot (before this fix, a hit 0.04 s before a cut pulled in a 7.7 s dialogue shot).
- **Measured on Deadpool (2016) 71:04-71:38, 6 fps, by eye** (`detect(span=(4245, 4315))`; frames and sheets in `cleanfilter-devlib/scratch/cover/`, not in the repo).
  - **Before:** cut 71:07.0-71:15.7, blur 71:30.1-71:32.4 and 71:34.0-71:35.6. Nudity was visible outside any blur or cut in 16 frames: 71:06.2-71:07.0, the first 0.8 s of the stage shot before the cut starts, 6 frames; and 71:33.7-71:35.2, 10 frames. In the second stretch NudeNet's box sat on the dancer at the left edge, while the topless dancer at the pole scored only 0.35-0.42 and was never boxed.
  - **After:** cut 71:06.1-71:15.8 and blur 71:30.6-71:35.4, which includes a whole-frame bridge over the 1.75 s cutaway. 0 frames with nudity outside the blur, and also 0 with the cut forced to blur.
  - **Caveat:** the shot 71:17.7-71:23.0 (legs and heels, with a dancer's bare hip and buttock in a thong at the frame edge) has no NudeNet hit at all, so neither version covers it.
  - **Run time:** coverage added 40 s (7 shots) to the 70 s span; whole-film cost scales with the number of accepted shots.
- **Open:**
  - Frame timestamps from `frames.frames_at` and `frames.iter_window` differ by about one frame. The slack covers this, but it should be fixed in `frames.py`.
  - The whole-frame threshold values were tuned on one scene.

## Nudity: parked on Dec 21 (owner decision), pick up here
The owner stopped nudity work here to finish the language pass first; the film being cleaned (Deadpool & Wolverine) has no real nudity as far as known. State: detection, second opinion, whole-shot coverage and correct frames are merged and on main. To do when this is picked up again, most valuable first:
1. Test on more films with real nudity of other kinds (daylight, bedroom, male nudity). Every true example so far is one purple-lit scene, and there is no male-nudity positive, so the verifier threshold (0.2) and the coverage thresholds are not proven. Build the labelled set outside the repo and re-measure with `scripts/eval_nudity_verifier.py`.
2. Recall: NudeNet misses are never looked at. Known misses: the Deadpool (2016) shot 71:17.7-71:23.0 (bare hip and buttock at the frame edge) and the whole 23:21-24:40 montage (found only by scene detection). Ideas: run the SigLIP nude/clothed prompts on person crops in shots next to accepted ones; lower the in-shot threshold further; treat an accepted shot's whole scene as suspect.
3. Fix the one-frame timestamp difference between `frames.frames_at` and `frames.iter_window` (hidden today by the 0.1 s slack).
4. Install the full re-run results into the Deadpool (2016) review sidecar (D&W gets them with the language pass).
5. Scene detection stays off by default until 3-5 more films are tested; its review-only items are often false (clothed kissing).
6. Nudity tiers (revealing / partial / full) are still deferred; ideas from Cleanplex worth trying: per-label thresholds and a verifier trained on the reviewer's own keep/blur decisions.

## Agreed order of remaining work (older list; "Next up" at the top replaces it)
1. Bridge cards for skipped scenes (done, see step 4).
2. Clean subtitles and the crude-sentence filter (done, see step 3).
3. Auto-analysis by age rating (built, see below).
4. Running natively on a Windows GPU (done, see "Native Windows GPU analysis" under Environment).
5. Nudity tiers (deferred).
6. README screenshots (done).

## Automatic analysis by age rating (built)
- `ratings.py`: US film and TV scales, parsing (other countries -> unknown), Plex lookup (`/library/sections/{key}/all?type=1|2|4`, matched to files by path suffix, cached in `ratings-cache.json`), `.nfo` fallback.
- `autoanalyze.py`: settings (`auto-analyze.json`, off by default), watcher thread (scan, stable-file check, skip rules, one auto job at a time, not during user jobs, quiet hours), confirmed "queue existing" action. Endpoints `GET/PUT /api/auto`, `POST /api/auto/queue-existing`, `POST /api/ratings/refresh`. Jobs carry `origin` and `reason`.
- UI: **Auto** tab, rating pill and filter in the library, "auto" badge and reason in the jobs list.
- Not yet verified against a real Plex server (all Plex responses are mocked in tests): the exact `contentRating` fields for episodes, and whether path matching holds for the owner's mounts.
- Sign in with Plex (built, `plexauth.py`): plex.tv PIN link flow (`POST /api/v2/pins?strong=true`, poll `/api/v2/pins/{id}`, `/api/v2/user`, `/api/v2/resources`), server and connection picker, per-server access token stored in `plex-connection.json` (account token dropped after the pick), connection test with library paths and a user-editable Plex-to-app path prefix map (`plex-paths.json`, also used for ratings lookup and scan triggers). `PLEX_URL` / `PLEX_TOKEN` still win. Endpoints under `/api/plex/auth/*`, `/api/plex/test`, `/api/plex/paths`. All HTTP mocked in tests; the live flow against plex.tv is unverified.
- Ideas: optional free metadata source (for example OMDb or TMDb with the owner's own key) as a third rating source; per-title rating override in the UI.

### Audio tracks, preview and the clean library (built, December 2026)
- **Main audio track by language.** `media.audio_languages` / `pick_audio_stream`: a track's language is its tag or, when missing and the file has several tracks, a weighted Whisper language vote over up to seven 30 s samples, cached in `audio-languages.json` in the config folder. A D&W remux: stream 0 untagged Russian dub, 1 English TrueHD 7.1 (main), 2 English AC3 5.1. Render keeps the main track first and default, plus same-language tracks that line up with it (`tracks_aligned`, 0.05 s); other languages are dropped unless `--keep-other-audio`. Output tracks carry language tags; verify checks every kept track.
- **Preview sounds like the render.** `/api/media/{id}/clip?clean=1&mutes=...&mode=...` copies the original clip's video and re-encodes only the audio through the renderer's mute graph (main track, real layout, stereo). The review player has an Original / Clean switch and rebuilds the clip when a keep / mute choice changes (unsaved included). Limit: the centre-mode preview uses the level test but not the channel-group transcription (too slow for a clip).
- **Clip sync.** Clips decode from 12 s earlier and trim; a plain fast seek leaves broken leading frames on open-GOP `.m2ts`/HEVC. No audio or video offset was measurable against a reference decode on D&W (`tests/test_preview_clip.py`).
- **Subtitles over the player** from `POST /api/media/{id}/subtitles/clean` (same cleaning as the render, original film time), drawn from the player clock.
- **Clean library output** (`CLEANFILTER_CLEAN_LIBRARY`, output mode `clean-library`, per-render override): Plex-named copy in a separate root, originals untouched.
- **Open:** mute timing. The padding numbers were measured against Whisper word times, which are unreliable (a mute stored at 96.08 to 96.61 falls after the word "hell" in D&W); the subtitle-first detection work on `applehat/subs-first` owns timing from here. Preview of the centre mode is approximate. `verify` re-simulates the clean audio from the render's filters instead of decoding the rendered file.

## Later ideas
- NudeNet threshold tuning (320n gives false positives); CLIP as a second opinion.
- Plex auto-scan after render via `PLEX_URL` / `PLEX_TOKEN`.
- Plex integration through Editions or Versions.
- AI voice replacement for muted words: for each mute, rewrite the sentence with a clean substitute, then synthesize it with a local voice-cloning TTS (XTTS / OpenVoice / F5-TTS; check licenses), loudness- and timing-matched and crossfaded in. Needs per-speaker reference audio. Not implemented.

## Known limitations
- NudeNet 320n false positives (robots and props in Tears of Steel). Review-first absorbs this. `--threshold` or `--min-hits 2` reduce it.
- Whisper can miss shouted lines over music. With subtitles the close pass still mutes them (by the line when the word cannot be pinned down); without subtitles they can be missed.
- Timing from subtitles alone (`--source subs`) is estimated; the default path times every subtitle word with the close pass, and falls back to muting the whole line when it cannot.
- Cuts drop chapters, and image-based subtitles can't be retimed.
- Cut and blur renders re-encode the whole video and drop Dolby Vision layers and HDR10+ metadata (the HDR10 base and mastering metadata are kept). A Dolby Vision profile 5 file has no HDR10 base and would render with wrong colours.
- Bridge-card summaries are drafts from a 4B model; names and details can be wrong.
- Blur and cut outputs are re-encoded, so they're larger and slower than mute-only.
- On surround tracks a mute silences the dialogue channel by default (every channel for shouted words and words the other channels carry); `--mute-mode all` silences everything. Stereo tracks are always muted fully.
- Without the close pass (`--no-close-pass`, or words only Whisper heard and the close pass could not confirm), word timing from whisper.cpp word segments is only 0.1 to 0.5 s accurate. With the old 0.12 s end padding about 40% of mutes left a listed word recognisable by Whisper; with 0.4 s a verification pass still finds a few (see `docs/reference/multipass-report.md`), which is what Check mutes and `--verify-fix` are for.
- The mute check uses the same speech model as the analysis, so it cannot find a word that model cannot recognise, and it cannot tell whether a person could still understand a half-muted word.
