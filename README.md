<p align="center">
  <img src="assets/branding/banner.png" alt="Plex Clean Filter logo: a teal and gold audio waveform with a pixelated blur block in the middle, next to the title Plex Clean Filter and the tagline Local, free, review-first content filtering for your Plex library" width="100%">
</p>

<p align="center">
  <a href="https://github.com/applehat/plex-clean-filter/actions/workflows/docker.yml"><img src="https://github.com/applehat/plex-clean-filter/actions/workflows/docker.yml/badge.svg" alt="CI status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
</p>


Local, free VidAngel-style content filter for a Plex library. It finds profanity
(including taking the Lord's name in vain) and nudity, writes a **review file per
title**, and after you approve it renders a cleaned **Plex edition**
`Title (Year) {edition-Clean}.mkv` next to the original, with matching retimed
and masked subtitles. Original files are never modified or deleted.

Everything runs locally: FFmpeg, faster-whisper, NudeNet, OpenCV. No cloud services.
Released under the MIT license.

## Screenshots

<!-- Screenshots: real screenshots of the live web UI (library, review, jobs) will be added here. -->

## Workflow (review-first)

1. **Analyze** runs the detectors and writes `<video>.cleanfilter.json` with
   `"status": "pending_review"`.
2. **Review**: change a segment's `action` to `mute`, `cut`, `blur` or `keep`,
   adjust `start`/`end`, add or delete segments.
3. **Approve** marks the review approved.
4. **Render** writes the cleaned edition. It refuses to run unless the review is approved.

You can do all of this from the web UI, or from the command line.

## Web UI (port 8787)

The Docker image starts the web UI by default.

- Browse and search the mounted libraries (movies and TV), with badges for titles that
  already have a review file or a Clean edition.
- Start **Analyze** as a background job (one at a time) with live progress and logs.
- Review screen: every segment with time, action, category, confidence and reason.
  Play a short preview around each segment (a small transcoded clip, or the original
  streamed with HTTP Range/seek). Change the action, adjust start and end, add or
  delete segments, and save back to the JSON.
- **Approve**, then **Render** with progress. If `PLEX_URL` and `PLEX_TOKEN` are set,
  a Plex library scan can be triggered after the render.
- Output mode: `CLEANFILTER_OUTPUT_MODE=same-folder` (default, next to the original) or
  `separate-dir` (into `CLEANFILTER_OUTPUT_DIR`).

**Security note:** the web UI has no login. It is meant for your LAN or tailnet only;
do not expose port 8787 to the internet.

Run it locally:

```bash
./cleanfilter serve --host 0.0.0.0 --port 8787 --library /data/Movies --library "/data/TV Series"
```

## Install on Unraid

The image is published at `ghcr.io/applehat/plex-clean-filter:latest` (NVIDIA/CUDA 12 build).

1. Install the **Nvidia Driver** plugin and make sure your NVIDIA GPU is working.
2. Download the template into Unraid's user templates folder (Unraid terminal):

   ```bash
   mkdir -p /boot/config/plugins/dockerMan/templates-user
   curl -fsSL -o /boot/config/plugins/dockerMan/templates-user/my-plex-clean-filter.xml \
     https://raw.githubusercontent.com/applehat/plex-clean-filter/main/unraid/plex-clean-filter.xml
   ```

3. In the Unraid web UI go to **Docker → Add Container**, pick **plex-clean-filter**
   from the *Template* dropdown, check the values below, and click **Apply**.

| Field | Value |
| --- | --- |
| Name | `plex-clean-filter` |
| Repository | `ghcr.io/applehat/plex-clean-filter:latest` |
| Network Type | `bridge` |
| Extra Parameters | `--runtime=nvidia` |
| WebUI Port | `8787` → `8787` |
| Media (Path) | `/data` → `/mnt/user/Media`, read/write (same mount Plex uses) |
| Appdata (Path) | `/config` → `/mnt/user/appdata/cleanfilter` |
| Libraries | `CLEANFILTER_LIBRARIES=/data/Movies,/data/TV Series` |
| Output Mode | `CLEANFILTER_OUTPUT_MODE=same-folder` |
| NVIDIA_VISIBLE_DEVICES | `all` |
| NVIDIA_DRIVER_CAPABILITIES | `all` |
| Plex URL / Plex Token (optional) | `PLEX_URL`, `PLEX_TOKEN` |

Then open the WebUI (`http://<server>:8787/`) and pick a title.

Without the template, use **Add Container**, switch to *advanced view*, and enter the
same values: repository, network bridge, extra parameters `--runtime=nvidia`, port
8787, the two paths, and the variables.

The container must mount the media at the same container path Plex uses (`/data`),
so paths line up if you use the optional Plex scan.

### GPU notes (older NVIDIA cards)

* **Encoding** uses NVENC when available (`h264_nvenc` first), otherwise the CPU.
* **NudeNet** uses CUDA through onnxruntime-gpu 1.20, which still includes Maxwell
  (sm_52) kernels. Newer onnxruntime-gpu releases dropped them.
* **Whisper** has two engines. CTranslate2 (faster-whisper) wheels only include kernels
  for sm_53 and newer. whisper.cpp is built with CUDA for sm_52, sm_61, sm_75 and sm_86,
  so it runs Whisper on the GPU on Maxwell cards such as the Quadro M4000 too.
  See [Transcription backends](#transcription-backends) for how the backend is chosen.
* The CUDA 12.6 base image is used because CUDA 13 dropped Maxwell.

## Install from source

```bash
git clone https://github.com/applehat/plex-clean-filter
cd plex-clean-filter
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
sudo apt-get install -y ffmpeg          # plus espeak-ng and flite only to rebuild the synthetic test clip
./cleanfilter info                      # shows detected GPU / working encoders
```

## Command line

```bash
CF=./cleanfilter
V="/data/Movies/Movie (2010)/Movie (2010).mkv"

$CF analyze "$V"                    # -> Movie (2010).cleanfilter.json, status pending_review
$CF analyze "/data/Movies/Some Folder" --recursive --limit 5
$CF show "Movie (2010).cleanfilter.json"
$CF approve "Movie (2010).cleanfilter.json" --by me
$CF render "$V"                     # finds the review file next to the video
$CF render "$V" --bleep             # 1 kHz bleep instead of silence
$CF render "$V" --force             # skip the approval check
$CF render "$V" --dry-run           # print the ffmpeg command
$CF render "$V" --subtitle-style clean   # stars (default) | clean | playful | remove
$CF analyze "$V" --crude            # also flag crude/sexual sentences (experimental)
$CF serve                           # web UI on port 8787

# individual detectors (write detector JSON, not review files)
$CF detect-profanity "$V" [--source whisper|subs|auto|both] [--backend auto|whispercpp|faster-whisper] [--model large-v3-turbo|small|...] [--tiers strong,blasphemy|all]
$CF compare-reviews A.cleanfilter.json B.cleanfilter.json   # diff two analyses of the same title
$CF detect-nudity "$V" [--fps 2] [--threshold 0.45] [--policy auto|cut|blur] [--cut-longer-than 10]
$CF detect-crude "$V" | movie.srt [--subs movie.srt] [--mute-threshold 0.5]   # crude-sentence scores

# EDL export for review in other tools
$CF make-edl "Movie (2010).cleanfilter.json" -o "Movie (2010)"   # .edl + .combined.json
```

Useful options: `--review-dir`, `--work-dir`, `--out-dir`, `--edition Name`,
`--encoder auto|nvenc|qsv|vaapi|software`, `--codec auto|h264|hevc`,
`--blur-method gaussian|box|pixelate`, `--blur-boxes interpolate|hold`,
`--no-subtitles`, `--no-mask-subs`, `--subtitle-style stars|clean|playful|remove`,
`--substitutions FILE`, `--overwrite`, `--device auto|cpu|cuda`.

Environment variables: `CLEANFILTER_CONFIG` (folder holding `profanity.txt`, default
`/config` in Docker), `CLEANFILTER_LIBRARIES`, `CLEANFILTER_OUTPUT_MODE`,
`CLEANFILTER_REVIEW_DIR`, `CLEANFILTER_WORK_DIR`, `CLEANFILTER_OUTPUT_DIR`,
`CLEANFILTER_WHISPER_MODEL`, `CLEANFILTER_WHISPER_BACKEND`, `CLEANFILTER_MODELS_DIR`,
`CLEANFILTER_WHISPERCPP_BIN`, `CLEANFILTER_THREADS`, `CLEANFILTER_DEVICE`,
`CLEANFILTER_VAAPI_DEVICE`, `CLEANFILTER_PORT`, `PLEX_URL`, `PLEX_TOKEN`,
`CLEANFILTER_SUBTITLE_STYLE` (global default subtitle style, `stars` if unset),
`CLEANFILTER_SUBSTITUTIONS` (substitution map file), `CLEANFILTER_CRUDE_DOWNLOAD=0`
(never download the crude-sentence model).

In Docker, CLI commands work too, e.g.
`docker exec plex-clean-filter python3 -m cleanfilter info`.

## Docker images

* `Dockerfile.cuda`: NVIDIA image (CUDA 12.6 + NVENC). This is the published
  `ghcr.io/applehat/plex-clean-filter` image.
* `Dockerfile`: CPU image with Intel QSV/VAAPI support (`/dev/dri`). Built in CI but not published.

`Dockerfile.cuda` does not compile whisper.cpp. It copies the prebuilt CUDA build from
`ghcr.io/applehat/whispercpp-cuda:v1.9.6` (whisper.cpp v1.9.6, CUDA 12.6, sm_52/61/75/86,
built on Ubuntu 24.04 to match the runtime base). The recipe is
`docker/whispercpp.Dockerfile`; the manual **whispercpp-prebuilt** workflow can rebuild and
push it, or build it locally:

```sh
docker build -f docker/whispercpp.Dockerfile -t ghcr.io/applehat/whispercpp-cuda:v1.9.6 docker
docker push ghcr.io/applehat/whispercpp-cuda:v1.9.6
```

**NudeNet frame decoding.** Frame sampling uses NVIDIA NVDEC (`ffmpeg -hwaccel cuda`) when an
NVIDIA GPU is present and the codec is one every NVDEC generation decodes (H.264, MPEG-2,
VC-1, MPEG-1). HEVC and other codecs stay on the CPU in auto mode, because Maxwell GPUs
(Quadro M4000) cannot decode HEVC. If CUDA decoding fails before any frame is produced, the
scan falls back to CPU decoding. `CLEANFILTER_HWDECODE=auto|cuda|cpu` overrides this. The
nudity JSON records `decoder` and `decoder_reason`.
* `docker-compose.yml`: example for non-Unraid hosts.

## Transcription backends

Both engines ship in the NVIDIA image, and `--backend auto` (the default) picks one:

1. **faster-whisper (CTranslate2) on CUDA**, when the GPU's compute capability is 5.3 or
   newer.
2. **whisper.cpp on CUDA**, on any NVIDIA GPU, including sm_52 cards such as the Quadro
   M4000, when the CUDA build of `whisper-cli` is installed.
3. **faster-whisper on the CPU**, otherwise.

`--backend whispercpp` or `--backend faster-whisper` (or the Backend selector in the
Analyze dialog) forces one engine. `cleanfilter info` and `/api/info` report which
backend and model `auto` resolves to and why, and the web UI shows it in the hardware
pill. `CLEANFILTER_WHISPER_BACKEND` changes the default.

**Models.** `--model` defaults to `large-v3-turbo` for whisper.cpp and `small` for
faster-whisper (the previous default, which stays CPU-friendly). whisper.cpp downloads
the ggml model on first use into `/config/models` (`CLEANFILTER_MODELS_DIR` overrides
this), logging download progress; models are not baked into the image.

| whisper.cpp model | Download | Notes |
| --- | --- | --- |
| `large-v3-turbo` | 1.6 GB | Default. Full precision (fp16). |
| `large-v3-turbo-q8_0` | 0.87 GB | 8-bit weights. Uses less VRAM, usually a little faster, quality very close to fp16. |
| `large-v3-turbo-q5_0` | 0.57 GB | 5-bit weights. Smallest and usually fastest, with a small accuracy loss. Useful if VRAM is shared with Plex transcodes. |

On an 8 GB card such as the M4000 all three fit; the quantized models leave more room
for NudeNet and NVENC running at the same time. Measure on your own hardware with
`compare-reviews` before choosing.

**Word timing.** Audio is extracted with ffmpeg to 16 kHz mono WAV. whisper.cpp runs
with Silero VAD by default (`--no-vad` turns it off) to skip silence and reduce
hallucinations. With VAD, whisper.cpp decodes a shortened "speech only" timeline, and
the per-token timestamps in its JSON are on that timeline, so cleanfilter asks for one
word per segment (`-ml 1 -sow`) and uses the segment times, which whisper-cli maps back
to the original timeline. Without VAD it groups token timestamps into words. DTW token
timestamps (`--dtw`) are only used without VAD. The resulting words go through the same
wordlist matching, subtitle cross-check, padding and review JSON as faster-whisper.

Word-segment starts can include the silence before a word, so a mute can start up to
about a second early (usually in silence). The mute end stays close to faster-whisper's.

**Recording and comparison.** The profanity JSON and the review JSON record
`backend`, `model`, `device`, VAD, and timings (seconds and seconds per minute of
video). To compare two analyses of the same title (profanity JSON or review JSON):

```bash
$CF compare-reviews run-small.cleanfilter.json run-turbo.cleanfilter.json
$CF compare-reviews a.json b.json --json
```

It lists backend, model, device and runtime per minute for each run, segments found by
only one run, and matched segments with start/end timing differences.

**Progress.** Both backends print `[whisper-progress]` lines while transcribing, and
the Jobs page maps them to the 20-55% band with a stage such as
`profanity (whisper.cpp large-v3-turbo) 34:10 / 1:52:00`.
The nudity scan prints `[nudity-start]` and `[nudity-progress]` lines and gets its own
stage in the 55-92% band, for example `nudity (nudenet) 28:00 / 1:52:00 (3360/13440 frames)`.

## Review JSON schema (`cleanfilter-review` v1)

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
     "samples": [{"t": 392.0, "boxes": [[0.04, 0.12, 0.20, 0.45, "FEMALE_BREAST_EXPOSED", 0.453]]}]}
  ]
}
```

* `status`: `pending_review` or `approved`.
* `action`: `mute`, `cut`, `blur`, `keep` (keep = ignore this detection).
* `suggested_action` keeps what the analyzer proposed, so edits are visible.
* `confidence` 0..1: Whisper word probability for speech; NudeNet score for visuals;
  0.4 for "subtitles only" suggestions; max 0.6 for subtitle-timed hits.
* Times are seconds on the original timeline. `samples[].boxes` are normalised 0..1.
* `subtitles` (optional, top level): `{"style": "stars" | "clean" | "playful" | "remove"}`,
  how muted words look in this film's subtitles. Missing = the global default.
* `subtitle_text` (optional, per segment): replacement text for this segment's word in the
  subtitles (`""` drops it); for a crude sentence it replaces the whole line.
* `category: "crude sentence"` segments quote the line in `label`; `confirmed: false` marks
  low-score, review-only suggestions (action `keep`).

## What each step does

**Profanity.** Uses faster-whisper or whisper.cpp (see
[Transcription backends](#transcription-backends)) with word-level timestamps. `--source subs` is a fast pass from sidecar/embedded
subtitles, with word times estimated inside each cue. When Whisper is used and subtitles
exist, subtitle hits that Whisper missed nearby are added as low-confidence suggestions.
Wordlist: `config/profanity.txt`, tiered `[tier:strong]`, `moderate`, `mild` (opt-in),
`blasphemy` (phrases like "oh my god", "jesus christ", "for god's sake"). Bare "God"
is not listed. `word*` is a prefix wildcard. Padding defaults: 0.08 s before, 0.12 s after.

**Nudity.** Frames sampled at 2 fps through NudeNet (320n). Default classes:
exposed genitalia, female breast, buttocks, anus. Hits are merged across gaps up to
1.5 s and padded 0.5 s. Boxes are stored per sampled frame.
Policy `auto`: cut if an explicit class (genitalia/anus exposed) appears or the
segment is longer than `--cut-longer-than` (10 s); otherwise blur.
NudeNet can produce false positives, which is one reason for review-first.

**Render.**
* mute only: video stream-copied, audio re-encoded with `volume=enable='between(t,a,b)':volume=0`
  (or a bleep mixed in).
* cut: kept ranges trimmed and concatenated, frame-accurate, video re-encoded.
* blur: frames go through OpenCV; only the NudeNet boxes are blurred (Gaussian by
  default, soft edges), interpolated between samples.
* Encoder auto-detect order: NVENC, then QSV, then VAAPI, then libx264/libx265.
  Each is tested with a tiny real encode first. If HEVC NVENC isn't available
  (some older cards), H.264 NVENC is used before falling back to the CPU.
* Output: `<name> {edition-Clean}.mkv` next to the original (or `--out-dir`).
  An existing `{edition-...}` tag in the source name is replaced.

**Subtitles.** All embedded text subtitle tracks and sidecar `.srt`/`.vtt` files are
collected (sidecars duplicating an embedded track are skipped). Cues inside cuts are
dropped, cues partly overlapping a cut are clipped, the rest are shifted earlier by
the cut time before them. Results are embedded in the MKV and written as
`<name> {edition-Clean}.srt` (or `.{lang}.srt` when there are several tracks).
Image-based subtitles (PGS/VobSub) are skipped.

Subtitle text follows your review, so what you read matches what you hear:

* A listed word is changed only if its language segment is set to **mute**. Words you set
  to **keep** stay as they are. Segments are matched to subtitle words by word and time
  (subtitle timing is approximate, so up to 3.5 s apart; the closest segment decides; one
  segment can cover several cues).
* A listed word with **no segment nearby** (for example one Whisper did not hear and the
  subtitle cross-check did not add, or a segment you deleted) is still hidden. This is the
  safe default; add a segment and set it to keep if you want the word shown.
* A manual mute segment hides the subtitle words spoken inside it.
* A muted **crude sentence** replaces the whole subtitle line with `[...]`.

How a muted word looks is set per film in the review screen ("Subtitles for muted words")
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

**Crude sentences (experimental, off by default).** Tick "Detect crude sentences" in
Analyze (or `analyze --crude`) to also catch lines that are sexual or crude by meaning,
even with no listed word ("I'd love a blow job."). Each transcript sentence and subtitle
line is scored by a local text model, Detoxify
[`unbiased-toxic-roberta`](https://huggingface.co/unitary/unbiased-toxic-roberta)
(`sexual_explicit` score, ONNX export, 125 MB, Apache-2.0, downloaded into `/config/models`
on first use). Before scoring, listed swear words are softened with the clean map
("ass" → "butt"), so a plain swear word does not count as sexual; "butt" alone is fine.
Lines scoring 0.5 or more become `crude sentence` segments that mute the whole line; lines
between 0.25 and 0.5 are added as review-only suggestions (hidden behind "Show unconfirmed
detections"). Scoring a whole film takes about 10 to 15 seconds on a CPU. It finds the
obvious lines well but misses euphemisms, so keep reviewing.

## Tests

```bash
python3 tests/make_synth.py        # build the synthetic test clip (needs espeak-ng)
PYTHONPATH=src python -m unittest discover -s tests -v
```

## License

MIT. See [LICENSE](LICENSE).
