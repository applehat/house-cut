<p align="center">
  <img src="assets/branding/banner.png" alt="Plex Clean Filter logo: a teal and gold audio waveform with a pixelated blur block in the middle, next to the title Plex Clean Filter and the tagline Local, free, review-first content filtering for your Plex library" width="100%">
</p>

<p align="center">
  <a href="https://github.com/applehat/plex-clean-filter/actions/workflows/docker.yml"><img src="https://github.com/applehat/plex-clean-filter/actions/workflows/docker.yml/badge.svg" alt="CI status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
</p>


Local, free VidAngel-style content filter for a Plex library. It finds profanity
(including taking the Lord's name in vain), crude and sexual lines, nudity and sex scenes,
writes a **review file per title**, and after you approve it renders a **clean copy**:
muted words, blanked scenes, blurred regions and matching cleaned subtitles, in one MKV.
The copy goes into a separate "clean" library folder (or next to the original as a Plex
edition `Title (Year) {edition-Clean}.mkv`). Original files are never modified or deleted.

Everything runs locally: FFmpeg, faster-whisper, NudeNet, OpenCV. No cloud services, with one optional
exception that is off until you set it up: a [language model](#crude-lines) that reads the dialogue to find innuendo.
Released under the MIT license.

## Current state (December 22, 2026)

One film has been taken all the way through on the owner's machine (Windows 11, RTX 3070 Ti): a
56 GB 4K HDR remux of a 2 h 08 m film became a 7.3 GB 1080p SDR clean copy in 32 minutes of rendering,
after about 16 minutes of analysis. What follows is what that run and the tests behind it showed.

**Works, and was used on that film**

| Step | What it does | Measured |
| --- | --- | --- |
| Language | Subtitles are the record of what is said; Whisper and a forced aligner time each listed word, and a word that cannot be pinned down mutes its whole line | 228 mutes; every listed subtitle word covered |
| Crude lines | A language model you configure (DeepSeek preset, any OpenAI-compatible endpoint) reads the script for innuendo, crude jokes, slurs and swear words the list does not have, and suggests a clean rewrite of each line | 173 lines, about $0.29 for the film; it over-flags (a song lyric was muted) |
| Review | A list to skim on a phone or desktop: the line, what its subtitle will read, mute or keep; previews play the audio as it will be rendered | used by the owner on a phone |
| Mute repair | Before rendering, the muted audio is listened to and mutes are widened or added until no listed word is recognised | 8 minutes; 6 to 18 words fixed per run, 0 left |
| Surround muting | The dialogue channel is silenced and music plays on; shouted words and words carried by other channels silence everything | chosen by ear by the owner |
| Cut scenes | Black screen and silence for the scene's length ("Scene removed"); the film keeps its length | 2 scenes |
| Picture | 1080p SDR by default (also 4K SDR, 4K HDR, original); decode, scaling and tone-mapping on the NVIDIA card | 7.2 times real time |
| Sound | A stereo track with dialogue at full level, played by default, plus a 5.1 track; mixed down after the mutes | owner: "much better" than the 5.1 on a sound bar |
| Subtitles | A full cleaned track and a forced track with the lines long mutes silence | 210 words cleaned, 149 lines replaced |
| Output | Plex-named copy in a clean library folder, Plex scan | played from Plex |

**Built and tested, but not proven on a real film**

- Nudity detection and blur: measured on two films (see [What each step does](#what-each-step-does)); the
  verifier's true examples all come from one scene. Parked; treat the nudity list as suggestions.
- Sex-scene detection: on by default, mostly review-only suggestions, some false.
- Spliced cuts with bridge cards (the alternative to blanking): unit-tested and tried on excerpts; no full film.
- Automatic analysis of new media by age rating: tested against mocked Plex responses only.
- Reusing the saved transcript on re-analysis: works, but re-times some words it should keep.
- The Docker images: built and tested by CI on every push; the GPU picture route and the language-model
  pass have only been run natively on Windows.

**Known gaps** (the full list with details is in [ROADMAP.md](ROADMAP.md))

- A re-render repeats everything, including the picture encode, even when only a mute changed.
- A running job shows one line of status and a wrong percentage, and cannot be cancelled from the UI.
- A cinema mix stays wide in the 5.1 track: quiet speech, loud action. There is no loudness option yet.
- The mute repair hears slightly different things on each run.
- The Plex scan after a render refreshes every library, not only the clean one.
- Whether the subtitles written to the clean copy are corrected for a drifting subtitle file is unchecked.

## Screenshots

The film shown is *Night of the Living Dead* (1968), which is in the public domain, analysed by the app
with its default settings and no language model.

**Review**: the list of what was found, what each subtitle will read, and mute or keep. The player plays the
clean version, or the original to compare.

<img src="assets/screenshots/review.png" alt="Review page: the film paused on a muted line, the timeline with the mute marked, and a list of seven language items each with its line, its cleaned subtitle and mute or keep buttons" width="100%">

<table>
<tr>
<td width="34%" valign="top"><b>The same review on a phone</b><br><br>
<img src="assets/screenshots/review-phone.png" alt="Review page on a phone: small player on top, filter chips, then the list of lines with mute and keep buttons" width="100%"></td>
<td valign="top"><b>Library</b>: what has been analysed and what is waiting for review<br><br>
<img src="assets/screenshots/library.png" alt="Library page listing three films with their review status and number of segments" width="100%"><br><br>
<b>Jobs</b>: one at a time, with progress<br><br>
<img src="assets/screenshots/jobs.png" alt="Jobs page with one finished analysis and one running" width="100%"><br><br>
<b>Render</b>: picture, sound and how cut scenes look<br><br>
<img src="assets/screenshots/render.png" alt="Render dialog with output, encoder, picture, sound, cut scene and codec choices" width="100%"></td>
</tr>
</table>

<sub>Also in the library: <i>Sintel</i> and <i>Tears of Steel</i>, (CC) Blender Foundation, durian.blender.org and mango.blender.org, CC BY 3.0.</sub>

## Workflow (review-first)

1. **Analyze** runs the detectors and writes `<video>.cleanfilter.json` with
   `"status": "pending_review"`.
2. **Review**: change a segment's `action` to `mute`, `cut`, `blur` or `keep`,
   adjust `start`/`end`, add or delete segments. For a cut, choose what viewers see
   instead (a short **bridge card** or a gentle cut, see [Cuts and bridge cards](#cuts-and-bridge-cards)).
3. **Approve** marks the review approved.
4. **Render** writes the cleaned edition. It refuses to run unless the review is approved.

You can do all of this from the web UI, or from the command line.

## Web UI (port 8787)

The Docker image starts the web UI by default.

- Browse and search the mounted libraries (movies and TV), with badges for titles that
  already have a review file or a Clean edition.
- Start **Analyze** as a background job (one at a time) with live progress and logs. The
  Analyze dialog lets you turn profanity, nudity and sex-scene detection on or off; the
  progress bar shows which stage is running (transcription, nudity scan, nudity confirmation,
  model downloads, sex scenes).
- **Review** each title on the Review tab (see [Reviewing a title](#reviewing-a-title)).
- **Approve**, then **Render** with progress. If `PLEX_URL` and `PLEX_TOKEN` are set,
  a Plex library scan can be triggered after the render.
- Output mode: `CLEANFILTER_OUTPUT_MODE=same-folder` (default unless a clean library is set, next to the original),
  `separate-dir` (into `CLEANFILTER_OUTPUT_DIR`) or `clean-library` (see below).

**A separate clean library.** Set `CLEANFILTER_CLEAN_LIBRARY` (or `serve --clean-library`) to a folder and
clean editions go there by default (set `CLEANFILTER_OUTPUT_MODE=same-folder` to keep them next to the
original); the Render dialog can still override it per render. The clean edition is written there with the title
folders of your original library and Plex naming, with no edition tag and no release tags in the name:
`Deadpool & Wolverine (2024)/Deadpool & Wolverine (2024).mkv` for a movie and
`Show (2019)/Season 01/Show (2019) - S01E02 - Title.mkv` for an episode. A Plex library that points at that
folder then needs nothing else. Mount the folder in Plex at the same path the app sees (the Plex scan
trigger matches the section by path and then scans the clean library's section). The file is self-contained: the
video, the main soundtrack first and flagged default (plus aligned same-language tracks), and the cleaned
subtitles. Originals are never touched, moved or deleted by this or any other option, and the app does
not offer to delete them; two versions of one title (a 2160p and a 1080p file) map to the same clean file name, so the second render
asks before overwriting. Files in the clean library are not listed as source films.

**Security note:** the web UI has no login. It is meant for your LAN or tailnet only;
do not expose port 8787 to the internet.

Run it locally:

```bash
./cleanfilter serve --host 0.0.0.0 --port 8787 --library /data/Movies --library "/data/TV Series"
```

### Reviewing a title

The **Review** tab, with no title picked, lists every title whose review is waiting for
approval, newest first. Pick one (or use **Review** on a library row) to open it. The page
address contains the title (`#review/<id>`), so you can bookmark it or send the link;
`#jobs` opens the Jobs tab the same way.

- **Player and timelines.** A large player sits above two timelines. The *whole-movie* bar
  shows every segment as a marker (tap or drag to seek). The *zoomed strip* shows the
  selected segment's neighbourhood with handles you drag to adjust its start and end.
  *Lead-in* (2, 3 or 5 s) sets how much plays before a segment. Previews are short
  browser-playable clips made on demand (the original is streamed with Range requests
  when your browser can play it); the clips for the next segments are fetched ahead of time.
- **Original / Clean.** The switch above the player chooses what you hear and see.
  *Original* is the film as it is (the main soundtrack, nothing muted, blurred or cut).
  *Clean* is what the clean edition will be: the server makes each short clip with its audio run
  through the same mute graph the render uses (the film's mute mode, the main audio track with its real
  channel layout, then a stereo downmix), using your keep / mute choices as they are right now,
  saved or not; change a segment and the clip is rebuilt. Blurred regions are blurred and cuts are
  skipped on the picture. In *centre* mute mode the preview uses the level test but not the
  channel-group transcription, so it can leave a word in the surround channels that the render
  would silence; use *Check mutes* for the real answer. The original is streamed straight from the
  file only in *Original* mode, and only when the browser can play the file and its main
  soundtrack is the first audio track.
- **Subtitles over the player.** The *Subtitles* menu shows the subtitles that will be written
  into the clean edition (cleaned with the film's subtitle style and your current keep / mute
  choices), *Original* shows the untouched text, *Off* hides them. They are drawn from the player's
  film-time clock, on the original timeline, so they line up with every preview clip.
- **Actions.** Language segments (profanity and crude sentences) can only be **mute** or
  **keep**. Picture segments (nudity and sex scenes) can be **blur**, **cut** or **keep**.
  *Keep* means "leave this alone".
- **Cuts.** For a **cut**, the panel also shows *In the clean edition*: **Fade to a card** (a
  bridge card) or **Gentle cut, no card**, an editable card text, and a **Write summary** button
  that asks a local language model to describe what the story loses in that cut (see
  [Cuts and bridge cards](#cuts-and-bridge-cards)).
- **Subtitles.** *Subtitles for muted words* (under the title) picks how muted words look in
  this film's subtitles: `*****`, clean words, playful words or removed (see
  [Subtitles](#what-each-step-does)). The segment panel shows what the selected word will
  become and lets you type custom subtitle text for that segment; a muted crude sentence
  shows `[...]` for the whole line.
- **The list.** The review is a list you skim: accept what is suggested and spot-check. Each row shows
  the time, the word or line, **what the clean subtitles will read** for it (the replacement word, the
  whole cleaned line for a line mute, `[...]` or your own text for a crude line), the language model's
  **suggested subtitle** with a *Use* button, and the mute / keep switch. *Use all N suggested subtitles*
  above the list applies every suggestion at once. Tap a row to play it; on a phone its details (what goes
  silent on surround tracks, custom subtitle text, start and end) open under the row and a second tap
  closes them. There is no one-by-one review queue.
- **Filters.** The chips at the top of the list pick the kind of content: *Language*, *Nudity*,
  *Sex scenes*, *Crude sentences* or *Manual* (only kinds this film has). Under *Language* you can
  narrow to a word tier (*Strong*, *Moderate*, *Blasphemy*, *Mild*; a word in two tiers counts under
  both) and switch between **By time** and **By word** (all occurrences of a word together, with
  one-click mute or keep for the whole group). Every chip's number is the number of rows it shows.
- **Likely and less certain.** Everything in the list is a suggestion from a detector. When a
  detector is unsure (a nudity hit seen in too few neighbouring frames, see
  [Nudity](#what-each-step-does); a weak sex-scene block; a crude sentence below the mute
  threshold) the item comes in as *keep* and is shown **faded, with a "less certain" tag**, in
  its place in the list, together with why it was flagged ("seen in 2 of 18 nearby frames").
  Nothing is hidden: pick blur, cut or mute on any of them that is real. When a kind has both,
  *Likely* and *Less certain* chips split it. Nudity hits that the second opinion rejects (costumes, faces, hands, objects)
  are not in the list at all; the nudity JSON keeps them under `rejected`.
- **Bulk actions.** The *Bulk actions* panel follows the filters: per tier under Language
  ("Mute all strong"), and per kind for the others ("Blur all likely nudity", "Cut all sex scenes";
  "likely" leaves the less certain ones alone). With a kind picked it shows only that kind's
  actions. *Accept everything scoring 90% or more* marks those items reviewed without changing
  them; *Reset to suggested* puts back what the detector suggested.
- **Detection thumbnails.** Nudity and sex-scene items show a thumbnail (with the detected boxes
  drawn on nudity detections). Thumbnails and preview clips are decoded from before the requested
  time, so Blu-ray `.m2ts` files do not show grey, blocky pictures, and HDR films are tone-mapped so
  they do not look washed out. Tap it to see that frame larger in a popup over the page; tap
  anywhere or press **Esc** to close it. The page stays where it was, and you decide on the row
  itself.
- **Check mutes.** Listens to the clean audio of the saved review and lists listed words that can still be
  recognised (see [What each step does](#what-each-step-does)). Each row jumps to that time; **Widen** and
  **Add mute** fix it in one click. *Muting on surround tracks* (under the title) chooses, per film, between
  silencing every channel and silencing only the dialogue channel.
- **Saving.** *Save* writes the review file. Editing an approved review sets it back to
  *pending review*, so it has to be approved again before rendering.

The layout also works on a phone: the library becomes one card per title, the review screen
stacks with the player pinned at the top, and dialogs open as bottom sheets.

For trying the interface without a real library, `scripts/dev_server.py` starts the web UI on
a throwaway synthetic library with a realistic review file (everything lives under `.dev/`):

```bash
uv run --no-project --python 3.12 --with fastapi --with uvicorn --with numpy python scripts/dev_server.py --port 8791
```

Options: `--port N` (default 8790), `--lib DIR` (also serve a folder, repeatable), `--host H`
(use `0.0.0.0` to open it from a phone on your network) and `--reset` (regenerate the sample
review).

### Automatic analysis of new media (off by default)

The **Auto** tab can analyse new files by itself, so they are already waiting in the Review
queue when their age rating is at or above a level you choose (for example "PG-13 and above").
It only ever *analyses*: nothing is rendered until you review and approve the title.

- **Ratings** come from your Plex server (see [Connecting Plex](#connecting-plex-optional),
  matched to the file by path), then from `.nfo` files next to the media (`<mpaa>` / `<certification>`). No paid
  services. The rating is shown next to each title in the library, which can be filtered by it.
- Only the US film scale (G, PG, PG-13, R, NC-17, Unrated) and US TV scale (TV-Y, TV-Y7, TV-G,
  TV-PG, TV-14, TV-MA) are understood; a TV rating is compared with a film threshold as
  TV-14 = PG-13 and TV-MA = R. Another country's rating, or no rating, shows as
  **Rating unknown**, and by default unknown titles are *not* analysed (you can choose to
  analyse them anyway).
- Separate thresholds for movies and TV, which libraries to watch, what to detect (profanity,
  nudity, sex scenes) and optional quiet hours. Settings are saved in the config folder
  (`auto-analyze.json`).
- The watcher scans the library every two minutes (`CLEANFILTER_AUTO_INTERVAL`, seconds), waits
  until a new file has stopped changing, skips trailers/extras, rendered editions and anything
  that already has a review or Clean edition, and queues **one job at a time**. It does not start
  while a job you started is running unless you allow that. Jobs it starts are marked "auto" in
  the Jobs list with the reason (for example "new, rated R").
- Only media that appears after you switch it on is considered. **Queue existing media...**
  is a separate action that first tells you how many titles it would queue and asks you to
  confirm.

### Connecting Plex (optional)

Plex is only used to read age ratings and to ask your server to rescan after a render. You can
connect it two ways; either way you never have to find a token by hand.

- **Sign in with Plex** (Settings tab, *Plex connection*): press the button, approve the sign-in
  in the Plex page that opens in a new tab, then pick your server and a connection (local
  addresses are listed first; you can also type a URL). The app then shows a connection test:
  the server name, each library with its folder, and whether that folder matches one of the
  app's library folders.
- **Environment variables** `PLEX_URL` and `PLEX_TOKEN` still work. When both are set they
  take precedence over the signed-in connection, and the Settings tab says so.

**Path mapping.** Plex and this app often see the same media at different paths (for example
`/data/movies` in Plex and `/media/Movies` here). The connection test points out folders that
do not match and, when it can, suggests the mapping; you can also type your own prefix
mapping. It is used when looking up ratings and when asking Plex to rescan a folder.

**What the app sends to plex.tv.** This is the only place the app talks to plex.tv, and only for
signing in and finding your servers: the product name "Plex Clean Filter", a random client
identifier (generated once and kept in the config folder as `plex-client-id`), the sign-in PIN
and, to read your account name and server list, your account token. No titles, file names or
library paths are ever sent. After you pick a server the app talks only to that server.

**Which token is kept.** The account token is held in memory only while you choose a server and
is then forgotten. What is saved (in the config folder, file `plex-connection.json`, readable by
its owner only on Linux and macOS) is the chosen server's own access token as listed by
plex.tv, which is limited to that server. It is never written to a log or returned by any
page of the app: the app only shows "signed in as NAME, server NAME". **Sign out** deletes it.
Path mappings are saved separately in `plex-paths.json`.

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
| Output Mode | `CLEANFILTER_OUTPUT_MODE=same-folder` (or `clean-library`) |
| Clean Library (Path, optional) | `/clean` → e.g. `/mnt/user/Media/Cleaned Movies`, read/write; mount it in Plex at the same path |
| Clean Library Path | `CLEANFILTER_CLEAN_LIBRARY=/clean` |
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
* **NudeNet** uses CUDA through onnxruntime-gpu 1.20 in the Docker image, which still includes
  Maxwell (sm_52) kernels. Newer onnxruntime-gpu releases dropped them. (The native Windows setup
  below uses a current onnxruntime-gpu, which needs a newer GPU.)
* **Whisper** has two engines. CTranslate2 (faster-whisper) wheels only include kernels
  for sm_53 and newer. whisper.cpp is built with CUDA for sm_52, sm_61, sm_75 and sm_86,
  so it runs Whisper on the GPU on Maxwell cards such as the Quadro M4000 too.
  See [Transcription backends](#transcription-backends) for how the backend is chosen.
  The job log shows how whisper.cpp initialised (`[whisper.cpp] ...` lines) and prints a
  warning if the GPU was requested but the run used the CPU, so a silent CPU fallback is visible.
* The CUDA 12.6 base image is used because CUDA 13 dropped Maxwell.

## Running on Windows with an NVIDIA GPU

Analysis (Whisper transcription, NudeNet, the scene detector) runs natively on an NVIDIA GPU
under Windows; no Docker is needed. It was tested on an RTX 3070 Ti Laptop GPU (8 GB).
You need [uv](https://docs.astral.sh/uv/), ffmpeg and ffprobe on `PATH`, and a current NVIDIA
driver (the CUDA libraries come from pip packages; no CUDA toolkit install).

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup-windows-gpu.ps1
tools\cleanfilter.cmd info          # nvidia_gpu, whisper_cuda and onnx_cuda should be true
tools\cleanfilter.cmd analyze "D:\Movies\Movie (2010)\Movie (2010).mkv" --scenes
```

The script creates `tools\venv` (Python 3.12, `onnxruntime-gpu`, NudeNet, OpenCV) and downloads
the official whisper.cpp CUDA build (MIT) into `tools\whispercpp`. Models (Whisper
`large-v3-turbo`, NudeNet 640m, the scene model) download into `%CLEANFILTER_CONFIG%\models` on
first use (default `models\` in the repo). `faster-whisper` is deliberately not installed:
whisper.cpp is the GPU transcription engine on Windows.

How to check that each stage really used the GPU (the job log shows all of these):

* transcription: `[whisper.cpp] ... on GPU`, then `ggml_cuda_init: found 1 CUDA devices` and
  `using CUDA0 backend`. A `whisper_backend_init_gpu: no GPU found` line that appears *after* the
  model is loaded is the VAD model, which always runs on the CPU; it does not mean the
  transcription fell back.
* nudity: `[nudity-model] 640m on cuda` and `[nudity-decoder] decoder=nvdec`.
* scenes: `[scenes] scoring frames on cuda`.

If a stage says `cpu` where you expect `cuda`, the usual cause is that onnxruntime could not load
the CUDA/cuDNN libraries; run `tools\venv\Scripts\python.exe -c "import onnxruntime as o; o.preload_dlls()"`
and read the message. If a model download fails with a certificate error, Python's TLS store is
missing an intermediate certificate; the NudeNet download retries with `curl.exe`, and the
other downloads work from a browser or `curl` into the models folder.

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
$CF render "$V" --no-snap           # keep cut edges exactly as reviewed
$CF render "$V" --hard-cuts         # old-style hard splices: no snapping, fades or cards
$CF summarize "Movie (2010).cleanfilter.json"   # write bridge-card text for long cuts (local model)
$CF render "$V" --subtitle-style clean   # stars (default) | clean | playful | remove
$CF analyze "$V" --no-crude         # leave out crude lines (on by default)
$CF analyze "$V" --no-llm           # crude lines with the local filter only; nothing is sent anywhere
$CF analyze "$V" --thorough         # also listen to the centre channel (surround films; on by default with a GPU)
$CF analyze "$V" --no-thorough      # skip that second pass
$CF verify "$V"                     # build the clean audio, listen to it, list listed words still audible
$CF verify "$V" --fix               # widen leaking mutes / add missing ones, repeat up to 3 rounds
$CF render "$V" --verify            # check the muted audio after rendering (result in the job, never blocks)
$CF render "$V" --verify-fix        # repair the review first, then render
$CF render "$V" --mute-mode all     # surround: silence every channel (default: the dialogue channel only)
$CF serve                           # web UI on port 8787

# individual detectors (write detector JSON, not review files)
$CF detect-profanity "$V" [--source whisper|subs|auto|both] [--backend auto|whispercpp|faster-whisper] [--model large-v3-turbo|small|...] [--tiers strong,blasphemy|all]
$CF detect-profanity "$V" --mode guided    # only listen around subtitle lines with listed words (faster)
$CF detect-profanity "$V" --no-close-pass  # previous behaviour: Whisper word times, no close pass
$CF render "$V" --sidecar-subs             # also write .srt sidecars (subtitles are embedded in the MKV by default)
$CF compare-reviews A.cleanfilter.json B.cleanfilter.json   # diff two analyses of the same title
$CF detect-nudity "$V" [--fps 2] [--threshold 0.45] [--policy auto|cut|blur] [--cut-longer-than 10]
                         [--no-verify] [--verify-accept 0.2] [--no-tonemap] [--no-shot-coverage]
$CF detect-crude "$V" | movie.srt [--subs movie.srt] [--profanity profanity.json] [--no-llm]   # crude lines only
$CF detect-scenes "$V" [--nudity review.json] [--prompts FILE]   # sex-scene blocks (experimental)
$CF analyze "$V" --scenes                                        # include scene detection in a full analysis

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
`CLEANFILTER_VAAPI_DEVICE`, `CLEANFILTER_PORT`, `CLEANFILTER_NUDITY_MODEL`,
`CLEANFILTER_NUDENET_DOWNLOAD`, `CLEANFILTER_NUDENET_640M`, `PLEX_URL`, `PLEX_TOKEN`,
`CLEANFILTER_SUBTITLE_STYLE` (global default subtitle style, `stars` if unset),
`CLEANFILTER_SUBSTITUTIONS` (substitution map file), `CLEANFILTER_CRUDE_DOWNLOAD=0`
(never download the local crude-line model), `CLEANFILTER_CRUDE_TERMS` and `CLEANFILTER_CRUDE_PROMPT`
(paths of the crude-term list and the language model's instructions),
`CLEANFILTER_LLM_URL`, `CLEANFILTER_LLM_MODEL`, `CLEANFILTER_LLM_KEY` (the [language model](#crude-lines);
a key alone means DeepSeek, and a URL or key here replaces the connection saved in Settings),
`CLEANFILTER_SUMMARY_MODEL` (bridge-card summary model: `qwen3-4b` default, `phi4-mini`,
`qwen2.5-1.5b`), `CLEANFILTER_SUMMARY_DOWNLOAD=0` (never download the summary model),
`CLEANFILTER_CARD_FONT` (TrueType font for bridge cards),
`CLEANFILTER_PROFANITY_MODE` (`full` default, or `guided`), `CLEANFILTER_CLOSE_PASS=0` (no close pass),
`CLEANFILTER_ALIGN_MODEL` (path to the wav2vec2 ONNX aligner instead of downloading it).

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
VC-1, MPEG-1), or HEVC/VP9 on Turing and newer (compute capability 7.5+) and AV1 on Ampere and
newer. Other combinations stay on the CPU in auto mode, because Maxwell GPUs (Quadro M4000)
cannot decode HEVC. If CUDA decoding fails before any frame is produced, the
scan falls back to CPU decoding. `CLEANFILTER_HWDECODE=auto|cuda|cpu` overrides this. The
nudity JSON records `decoder` and `decoder_reason`. When ffmpeg has the `scale_cuda` filter, frames
are also scaled on the GPU and only the small picture is copied back, and the 2 fps scan skips
non-reference frames: on a 4K HEVC film that is about 15x real time instead of 1.4x. All frames
taken at a given time (thumbnails, the dense confirmation windows, letterbox samples, shot
boundaries near cut edges) are decoded from a point before that time on files without a seek index
(`.m2ts`, `.ts`), because a plain seek there lands on frames whose reference pictures are missing
and decodes as grey blocks; a frame that still looks like that is fetched again from further back.
* `docker-compose.yml`: example for non-Unraid hosts.

**Bridge cards in Docker.** The images include the DejaVu font (`fonts-dejavu-core`, about
3 MB) for card text; `tokenizers` (also used by the crude-sentence model) and onnxruntime run
the summary model. The summary model itself is not in the image: about 4 GB is downloaded into
`/config/models/summary` the first time someone presses **Write summary** or runs `summarize`
(sha256-checked; `CLEANFILTER_SUMMARY_DOWNLOAD=0` turns this off, and cards then say "Scene
removed." unless you type text).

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
* `confidence` 0..1: Whisper word probability for speech; NudeNet score for visuals;
  0.4 for "subtitles only" suggestions; max 0.6 for subtitle-timed hits.
* Times are seconds on the original timeline. `samples[].boxes` are normalised 0..1.
* `category` is `profanity`, `nudity`, `sex scene`, `crude sentence` or `manual`. Nudity segments also carry
  `confirmed` (false = seen in too few nearby frames, suggested action `keep`) and `confirm`
  (how many dense frames were checked and how many hit). Crude-sentence segments quote the line
  in `label`; `confirmed: false` marks low-score, review-only suggestions (action `keep`). Their `crude`
  object holds the `score`, `category`, `why`, the `judge`, the `line` with its `cue_span`, and how it was timed
  (`aligned`, `wide`, `line`, or `cue` = subtitle time). `analysis.crude.llm.usage` has the tokens used.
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
* `treatment` (cuts only): `bridge`, `plain` or `obscure` (reserved; renders as `bridge` for
  now). Missing = the default: `bridge` for "sex scene" segments and cuts of 5 s or more,
  otherwise `plain`. `card_text` is the card's sentence(s); empty = "Scene removed.".
* `transcript` (optional): Whisper segments, kept for card summaries and to keep cut edges out
  of the middle of a line.

## What each step does

**Profanity.** When the film has a full subtitle track, the subtitles are the main record of what is said
(SDH / hearing-impaired tracks are preferred: they are the most complete), and Whisper is the second source.
Every listed word in the subtitles gets a mute unless you set it to keep; listed words Whisper hears that the
subtitles do not have are added too. Wordlist: `config/profanity.txt`, tiered `[tier:strong]`, `moderate`,
`mild` (opt-in), `blasphemy` (phrases like "oh my god", "for god's sake", and bare "jesus" and "christ":
remove those two for religious films). Bare "God" and "Lord" are not listed. `word*` is a prefix wildcard.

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

The padding was chosen from a hand-checked truth set (see `docs/multipass-report.md`, "Close pass").
Every subtitle word ends up covered by a mute; the analysis records a per-word reconciliation and the number of
subtitle words left without a mute (`close_pass.reconcile.unmuted`, always empty).

**Runs of cursing.** Three or more listed words with gaps of 2 s or less, or a line with two or more listed
words whose mutes cover at least half of it, become one *run* segment over the line(s): it quotes the line,
is muted or kept as a whole, and the review panel's **Split into words** turns it back into one segment
per word. Mutes of 1.5 s or longer (runs and line mutes) are written to a forced subtitle track (see
Subtitles) so a viewer still knows what was said.

**Modes.** `--mode full` (default) also transcribes the whole film with Whisper, which finds listed words
the subtitles leave out; `--mode guided` only listens around the subtitle lines with listed words (faster;
see the report for what it misses). A film without subtitles always uses the full transcription, and its
words get the same close-pass timing (aligned against what Whisper heard). `--no-close-pass` (or
`CLEANFILTER_CLOSE_PASS=0`) goes back to the previous behaviour: Whisper word times with 0.08 s / 0.40 s
padding (`--pad-before`, `--pad-after`), subtitles as a cross-check. `CLEANFILTER_PROFANITY_MODE` sets the
default mode. `--source subs` is still the fast subtitle-only pass (word times estimated inside each cue).

The aligner model is [`facebook/wav2vec2-large-960h-lv60-self`](https://huggingface.co/facebook/wav2vec2-large-960h-lv60-self)
(Apache-2.0), an ONNX export of 1.26 GB downloaded into the models folder on first use and checked against a
sha256; `CLEANFILTER_ALIGN_MODEL` points to a local copy instead. It runs on the CPU (onnxruntime) and
needs about 2.5 GB of memory while aligning.

**Thorough analysis (second pass on the dialogue channel).** On a surround soundtrack the speech is in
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

**Checking the mutes.** `cleanfilter verify` builds the audio of the clean edition without the video
(the same mute filters the renderer uses; cut ranges are silenced so times stay the original ones),
transcribes it with Whisper, and lists every listed word it can still recognise, with its time and the
segment it belongs to (a *leak*: the mute does not cover the word) or *no segment* (a *miss*: the word was
never listed). Words in segments you set to **keep** are not reported. The result is stored next to the
review (`<name>.cleanfilter.verify.json`). In the review screen, **Check mutes** runs it as a job on the
saved review and lists the findings: each time jumps to that moment, **Widen** extends the mute over the word
and **Add mute** creates a segment for a miss (marked `source: check`). With `--fix` the command does that
itself and repeats up to 3 rounds (`--verify-rounds`); segments it adds are marked `source: verify`. After a
render, the Render dialog's *Check the muted audio afterwards* option (and `render --verify`) runs the same
pass; the count is shown in the Jobs list and stored in the job result, and a failed check never stops the render.
*Repair mutes first* (`--verify-fix`; ticked by default in the Render dialog) fixes the review before encoding:
it decodes each audio track once, listens to the whole muted film, widens or adds mutes for every listed word
still recognisable, then listens again around what it changed, up to three rounds (about 10 minutes on a
two-hour film with two English tracks on an RTX 3070 Ti; measured once).
The check re-creates the clean audio with the render's filters rather than decoding the finished file, and with several
kept audio tracks it checks each one. The check hears what Whisper hears: a word it cannot recognise may still be
understood by a person, and it is only as good as the wordlist.

**Muting on surround tracks.** By default a mute on a surround track silences **the centre (dialogue) channel
always, and the other channels only where they carry the word too**, so the music and effects of the scene play
on instead of a hole in the sound. A **shouted word** (the dialogue channel peaks at -21 dBFS or
more over its loudest 0.3 s; `CLEANFILTER_LOUD_DB`, 0 switches the rule off) silences every channel: its echo
in the other channels stays audible. (`CLEANFILTER_DUCK_DB` can also turn the other channels down by
that many dB during every dialogue-channel mute; off by default, it sounded abrupt.) In the review, each muted segment has
*Silence during this mute*: **Automatic** (the rules above), **Dialogue only** or **Everything**
(`mute_all` false / true on the segment); tapping a choice replays the segment so you can compare them.
`--mute-mode all`, or *Muting on surround tracks* in the review screen (stored per film) or the Render dialog,
silences every channel instead. The other channels are silenced
over a mute when their level relative to the centre is above -12 dB (`--centre-threshold`), when a transcription of
just those channels hears a listed word there, or when the segment is marked *mute everything* (the mute check
does that when a word stays audible). Stereo and mono tracks, and surround layouts without a centre channel, are
always muted fully, and so are the stereo downmix tracks in the same file.

**Audio tracks.** A film can carry several soundtracks: a dub listed first, commentary, a stereo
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

**Nudity.** Frames sampled at 2 fps through NudeNet. Default classes:
exposed genitalia, female breast, buttocks, anus. Hits are merged across gaps up to
1.5 s and padded 0.5 s. Boxes are stored per sampled frame.
Policy `auto`: cut if an explicit class (genitalia/anus exposed) appears or the
segment is longer than `--cut-longer-than` (10 s); otherwise blur.
A single frame is weak evidence, so each hit is **confirmed** before it is trusted: the
moments around it are re-sampled densely (`--confirm-fps`, default 12 fps) and the hit counts
only if the same class shows up in at least `--confirm-min-frames` (default 5) consecutive
dense frames with a consistent box, tolerating `--confirm-max-gap` (default 2) misses.
Hits that fail are not discarded: they stay in the review with the action *keep*
(`"confirmed": false` in the review file) and the review screen shows them faded as *less certain*. The confirmed blur boxes are grown by 25 %
on each side (`--box-margin`) so the blur covers the whole area. Per-class confirmation
thresholds can be set with `--class-thresholds` (the default raises exposed male genitalia
to 0.55 because that class produces the most false alarms; `none` removes the overrides).
Black letterbox bars are cropped before detection so films shot in wide formats are not
squashed into the model's square input (`--no-letterbox-crop` turns that off).
Two NudeNet models are supported (`--nudity-model`): `320n` (bundled, fast) and `640m`
(larger and more accurate, recommended on a GPU). `auto`, the default, uses `640m` when the
scan runs on CUDA and `320n` otherwise. `640m.onnx` (about 104 MB) is downloaded on first use
into the models folder (`/config/models` in Docker), checked against a sha256, and the job
log shows the download progress; if the download fails the scan falls back to `320n` with a
warning. Set `CLEANFILTER_NUDENET_DOWNLOAD=0` to never download (offline setups): `640m` is
then used only if the file is already in the models folder or `CLEANFILTER_NUDENET_640M`
points to it.
HDR films are tone-mapped to SDR before detection (NudeNet was trained on SDR pictures; on raw
PQ frames skin-tight costumes score higher). `--no-tonemap` turns that off.

**Second opinion on every nudity box.** NudeNet alone confuses skin-tight superhero suits,
faces, hands, bare male chests and round objects with exposed skin, and a costume looks the same in
every frame, so the dense confirmation cannot catch it. Every box NudeNet reports is therefore also
shown to SigLIP (the same local zero-shot image model the sex-scene detector uses) with plenty of
context around it (four and six times the box size, so it sees the whole person, not a patch of
fabric). SigLIP compares "a topless woman", "bare breasts", "naked buttocks", "a naked person"
against "a clothed person", "a person in a costume", "a man's bare chest", "a face", "a hand" and
"an object". A segment keeps its suggested blur or cut when, in at least half its frames, the
nude prompts win at least 20 % of the probability (`--verify-accept`, default 0.2). Segments
between 0.05 and 0.2, or with one frame at 0.5 or more, become *unconfirmed* **keep** items for
you to check; the rest are left out of the review (and listed under `rejected` in the nudity
JSON). `--no-verify` turns the second opinion off. It costs a few minutes per film on a GPU.
How well this works is measured, with numbers, in [ROADMAP](ROADMAP.md); NudeNet and the second
opinion can both still be wrong, which is one reason for review-first.

**The blur covers whole shots.** NudeNet misses frames (motion, a turned body, a partial view),
so a blur built from its hits alone switches off and on inside a shot, and the nudity flashes
between two blurs. Once a shot has accepted nudity, the blur now covers that shot from its first
frame to its last. The shot is re-detected at 6 fps. At each moment the blur covers every box seen
within half a second; across a longer miss the boxes on both sides are joined, and before the
first or after the last hit the nearest boxes are held to the shot's edges. Inside such a shot,
weaker boxes (down to 0.6 times the threshold) are covered too, so a second person is not left
out. When tracking is uncertain the whole frame is blurred for that shot: hits in under 30 % of
its frames, a very large region, or fast motion. Cutaways of up to 3 s between two covered shots
are covered as well. So are longer ones, up to 12 s, while covered shots make up most of the
scene so far. The covered shots become one segment, so a long stretch is suggested as a cut
(`--cut-longer-than`), with a bridge card. Shot cuts come from ffmpeg's scene score.
`--no-shot-coverage` goes back to blurring only around the hits.

**Sex scenes (on by default).** Scattered nudity frames do not tell you where a
scene starts and ends, so a second detector looks for whole scenes. It adds roughly 10 to 30 minutes
per film; turn it off with `--no-scenes` on `analyze` or the *Detect sex scenes* box in the Analyze
dialog, or run it alone with `detect-scenes "$V"`.
It decodes only the keyframes, finds shot boundaries, scores each frame with a local zero-shot
image model (SigLIP base, Apache-2.0, downloaded on first use into the models folder) against a list of text prompts, and groups the shots into scene blocks, snapping the
edges to shot cuts and gaps in dialogue. Sound tags in subtitles such as "(moaning)" and
overlapping nudity hits count as small extra evidence.
A block is only suggested as a **cut** when the evidence is strong: at least two distinct
shots with a frame scoring 0.8 or more, and a peak frame of 0.9 or more. Anything weaker
that still looks suspicious becomes an *unconfirmed* **keep** segment for you to look at, and
its confidence is capped so it can never become a cut by itself. The prompts live in
`scene-prompts.txt` in the config folder (written there with the defaults on first use, so you
can edit it):
add a line under `[neutral]` when something scores high wrongly, or under `[positive]` for
something it misses. The thresholds were tuned on a single film, so treat the detector as
experimental and always check its segments in review.

**Render.**
* **Picture** (`--picture`, *Picture* in the Render dialog, default `$CLEANFILTER_PICTURE` or `1080p-sdr`):
  `1080p-sdr` scales a larger picture down to 1080p and converts HDR to SDR (a 56 GB 4K HDR remux comes out
  at roughly 4 GB; measured on a 100 s excerpt), `4k-sdr` only converts HDR to SDR, `4k-hdr` only lowers the
  bitrate, `original` leaves the picture alone. A source that already fits the profile is copied untouched
  unless a blur, a blanked scene or a spliced cut has to change it.
  With an NVIDIA card the film is decoded, scaled and tone-mapped on the card (NVDEC, `scale_cuda`,
  `tonemap_opencl`) and encoded with NVENC: a 4K HDR film converted at about 8 times real time on an
  RTX 3070 Ti, against 2.3 times with the same steps on the CPU (measured on excerpts). Spliced cuts and
  blur still convert on the CPU, as do machines without NVENC; if the GPU route fails to start the render
  falls back to the CPU by itself. `CLEANFILTER_GPU_CONVERT=0` forces the CPU route.
* **Sound** (`--sound`, default `$CLEANFILTER_SOUND` or `both`): the mutes are made on the full surround
  track, then it is mixed down. `both` writes a **stereo track that plays by default** and a 5.1 track
  (AC-3 640 kbit/s); `stereo` and `5.1` write one of them; `original` keeps every kept track in its own
  layout. The stereo mix puts the dialogue channel into both sides at full level, behind a limiter: a
  cinema mix has quiet speech, the usual downmix turns it down further, and on a TV or sound bar it gets
  lost. A stereo source stays as it is. With a profile other than `original` the clean edition has one
  language track set, not the duplicates in other formats.
* **Cut scenes** (`--cuts`, default `$CLEANFILTER_CUTS` or `blank`): a cut without its own setting goes
  **black and silent for its length** ("Scene removed" on screen), so nothing is spliced and the film keeps
  its length; `splice` removes the scene instead (gentle cut or bridge card, below). Each cut can choose
  its own in the review.
* mute only: video stream-copied, audio re-encoded with `volume=enable='between(t,a,b)':volume=0`
  (or a bleep mixed in). With the default `--mute-mode centre`, surround tracks are split into channels
  (`channelsplit`), the centre gets the mute filter, the other channels are silenced over the spans the plan marks, and the channels are joined again.
* cut: kept ranges trimmed and concatenated, frame-accurate, video re-encoded, with
  gentle joins or bridge cards (see [Cuts and bridge cards](#cuts-and-bridge-cards)).
* blur: only the NudeNet boxes are blurred (Gaussian by default, soft elliptical edges),
  interpolated between samples. FFmpeg blurs the decoded frames itself; the app only streams
  a small greyscale mask per frame (480 px wide, scaled up in FFmpeg) that says where. So a
  blur render keeps the source's bit depth, colour signalling (BT.2020/PQ/HLG tags) and HDR10
  mastering-display / content-light metadata exactly as a cut-only render does. The blur
  strength of a segment follows its typical box size.
* Re-encoding (cuts or blur): the whole video stream is re-encoded, not only the changed spans
  (HEVC NVENC `-preset p5 -rc vbr -cq 21`, or libx265 `-crf 20 -preset medium`, H.264 libx264
  `-crf 18`). Dolby Vision layers and HDR10+ dynamic metadata are dropped; a Dolby Vision
  profile 7 or 8 film keeps its HDR10 base picture, but a profile 5 file (no HDR10 base) would
  show wrong colours and should not be rendered.
* Encoder auto-detect order: NVENC, then QSV, then VAAPI, then libx264/libx265.
  Each is tested with a tiny real encode first. If HEVC NVENC isn't available
  (some older cards), H.264 NVENC is used before falling back to the CPU.
* Output: `<name> {edition-Clean}.mkv` next to the original (or `--out-dir`).
  An existing `{edition-...}` tag in the source name is replaced.

**Subtitles.** All embedded text subtitle tracks and sidecar `.srt`/`.vtt` files are
collected (sidecars duplicating an embedded track are skipped). Cues inside cuts are
dropped, cues partly overlapping a cut are clipped, the rest are shifted earlier by
the cut time before them (minus the time of any bridge cards before them). Cleaning
happens on the original timeline, before this shift, so it matches the review's segment times.

The clean edition is **one MKV**: the main audio (the default audio track; other audio tracks are kept and
not default), the full clean subtitle track (tagged with its language, titled "Clean", not default, so
subtitles stay off unless chosen), and, when any mute is 1.5 s or longer, a **forced track** "English (muted
lines)" holding just the lines those mutes silence, cleaned the same way and retimed for cuts and bridge
cards, flagged *forced* and *default*. `render --sidecar-subs` (or a non-MKV output) also writes sidecars:
`<name> {edition-Clean}.en.srt` and `<name> {edition-Clean}.en.forced.srt`.

How Plex picks a forced track (from Plex's own documentation; not tested against a Plex server here): with the
account's subtitle mode *Shown with foreign audio* and *Auto-select audio and subtitle tracks* on, Plex shows a
forced subtitle track in the preferred subtitle language **even when the audio is in the preferred language**,
and otherwise shows no subtitles. A sidecar is recognised as forced by `.forced` in its name
(`Movie.en.forced.srt`); an embedded track by its forced flag. Forum reports on embedded forced tracks are
mixed (some clients need the forced flag *and* the default flag, which is why both are set), so if a client
ignores it, use `--sidecar-subs`. With *Always enabled* Plex shows a subtitle track in the preferred language
whenever there is one (which of the two it prefers is not documented); with *Manually selected* nothing is
shown unless you pick a track.

Image-based subtitles (PGS/VobSub) are not read yet: they cannot be cleaned, so they are not carried into the
clean edition, and they are not used for detection. See the ROADMAP for the OCR evaluation.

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

### Crude lines

Innuendo, crude jokes and slurs often contain no swear word. *Detect crude lines* (on by default; also in
auto-analysis) mutes such a line as a whole and shows `[...]` in the clean subtitles. Doubtful lines are added
as review-only *keep* suggestions. The review screen says why each line was flagged.

**With a language model (recommended).** Settings, *Language model for the crude-line pass*:

1. Keep **DeepSeek**, create a key at [platform.deepseek.com](https://platform.deepseek.com/api_keys) and paste it, or pick
   **Custom** for any OpenAI-compatible server: OpenAI (`https://api.openai.com/v1`), OpenRouter
   (`https://openrouter.ai/api/v1`), or your own Ollama (`http://BOX:11434/v1`) or llama.cpp.
2. Press **Test connection**, then **Save**.

This is the only feature that sends anything about a film to someone else: **the film's dialogue text**, as numbered
subtitle lines, goes to the provider you chose. The title, file name, audio and video are not sent. Your key is
stored in the config folder (`llm.json`) and is never shown again; change the server and you must enter it again.
The provider may charge for tokens: each job shows what it used, and Settings shows the running total and,
for DeepSeek, your balance. If the provider's content filter refuses a line, that line is added for review.

What the model looks for is in `crude-prompt.txt`, and lines with a term from `crude-terms.txt` are always flagged. Both are
editable in your config folder.

**Without one**, or when it cannot be reached, a local model (Detoxify
[`unbiased-toxic-roberta`](https://huggingface.co/unitary/unbiased-toxic-roberta), Apache-2.0, 125 MB) and the
term list do the job, and the job log says so. They find the obvious lines only: 37 to 39% of the crude
lines in two test films.

Lines are timed by aligning their words with the film's audio, because subtitle files can be seconds off.

## Cuts and bridge cards

A cut never jumps abruptly in the clean edition:

* **Snapping.** Each cut edge moves outward (a cut only ever grows) to a shot change or a gap in
  the dialogue if one is within about a second, so a cut does not chop a shot or a sentence.
  Shot changes are found with ffmpeg's scene score on a couple of seconds around each edge;
  dialogue comes from the saved transcript or the subtitles. Two cuts less than 1.5 s apart
  become one. `--no-snap` turns this off.
* **Gentle cut** (`plain`): a quick dip to black (0.25 s out, 0.25 s in) and a 0.12 s audio
  crossfade across the join. The crossfade takes 0.06 s of sound from each side of the join, so
  up to 0.06 s of audio from just inside the cut is mixed in at falling volume.
* **Bridge card** (`bridge`): the picture and sound fade out (0.75 s), a card is shown on
  black, then the picture fades back in. The card says *Skipped 1:19* and one or two sentences,
  e.g. "Wade and Vanessa spend a year together." It stays up 3.5 to 9 s depending on the
  amount of text, in a TV-readable size, with the sound silent. On HDR sources the text is drawn
  at about SDR white (not full PQ brightness).
* The output keeps the source's resolution, pixel format, colour signalling (HDR10 tags) and
  audio layout. Cut edges are put on the frame grid so picture and sound stay in sync however
  many cuts there are; subtitles shift by the cut time minus the card time.

**Card text.** Type it in the review panel, or press **Write summary** (or run
`cleanfilter summarize <review.json>`). The summary is written by a small language model that
runs locally on the CPU (or an NVIDIA GPU in the CUDA image) from the dialogue (the fullest
English text subtitle track, or the Whisper transcript):

* It sees the dialogue inside the cut, plus up to 20 lines from the 3 minutes before and 12 lines
  from the 2 minutes after, in clearly marked sections, and is asked for one short sentence about
  the skipped part only, stating nothing the dialogue does not support. A part that is mostly
  music is described as a montage.
* It may only use names found in that dialogue: SDH speaker labels, or capitalised words said at
  least twice (once mid-sentence) and never in lower case. A word said once ("Hollywood") is not
  a name.
* Every answer is checked against the dialogue: each capitalised word must be an allowed name or
  written that way inside the skipped part ("Happy Valentine's day"), a place ("at a party") must
  come from the dialogue, and at most one other content word may be missing from it. A failed
  answer is retried once with the offending words banned, then dropped.
* Sound tags such as "(Moaning)" and listed swear words are removed before the model sees the
  dialogue, and an answer that mentions anything sexual, nudity or a listed word is thrown away.

With no dialogue, no model or a rejected answer the card just says "Scene removed." A wrong card
is worse than a plain one, so the checks lean towards the plain card. Still read the text before
you approve: the check catches invented names and places, not every wrong detail (for example the
wrong one of two characters who are both named nearby).

The default model is [Qwen3-4B-Instruct-2507](https://huggingface.co/onnx-community/Qwen3-4B-Instruct-2507-ONNX)
(Apache-2.0, 4-bit ONNX, about 4 GB). It is downloaded into the models folder (`/config/models/summary`
in Docker) the first time you ask for a summary, checked against pinned sha256 sums, and runs
with onnxruntime, so there is nothing else to install. A card takes about 10 to 15 s on a laptop
CPU and 5 to 7 s on a GPU, after a one-time 20 to 40 s load. Set `CLEANFILTER_SUMMARY_DOWNLOAD=0`
to never download it.

## Tests

```bash
python3 tests/make_synth.py        # build the synthetic test clip (needs espeak-ng)
PYTHONPATH=src python -m unittest discover -s tests -v
```

## License

MIT. See [LICENSE](LICENSE).
