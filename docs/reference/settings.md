# Settings and variables

Most things are set on the **Settings** tab and saved in the config folder (`/config` in Docker). Environment
variables cover the rest. All of them are optional.

## Which one wins

- **Clean copies** (where they go, picture, sound, loudness, cut scenes): what you save in Settings wins over the variable. The command line only reads the variables.
- **Plex and the language model**: the variables win over what is saved in Settings.

## Folders and output

| Variable | What it does |
| --- | --- |
| `CLEANFILTER_LIBRARIES` | Folders with films, separated by commas |
| `CLEANFILTER_CONFIG` | Config folder (`/config` in Docker) |
| `CLEANFILTER_CLEAN_LIBRARY` | Starting value for the clean library folder |
| `CLEANFILTER_OUTPUT_MODE` | Starting value: `same-folder`, `clean-library`, or `separate-dir` |
| `CLEANFILTER_OUTPUT_DIR` | Folder for `separate-dir` |
| `CLEANFILTER_EDITION` | Edition name for copies next to the original (`Clean`) |
| `CLEANFILTER_REVIEW_DIR` | Keep review files here instead of next to the films |
| `CLEANFILTER_WORK_DIR` | Folder for detector output, and for new reviews when `CLEANFILTER_REVIEW_DIR` is not set |
| `CLEANFILTER_AUDIO_CACHE_GB` | Most disk space for [kept film audio](#kept-film-audio), in GB (`10`; `0` keeps nothing) |
| `CLEANFILTER_AUDIO_CACHE_DIR` | Folder for it (`audio-cache` in the work folder, or in the config folder when no work folder is set) |
| `CLEANFILTER_MODELS_DIR` | Folder for downloaded models |
| `CLEANFILTER_PORT` | Port of the web page (`8787`) |

### Where reviews are kept

| Set | New reviews go to |
| --- | --- |
| neither variable | next to the film |
| `CLEANFILTER_WORK_DIR` only | the work folder |
| `CLEANFILTER_REVIEW_DIR`, with or without the other | the review folder |

You can change these later without losing reviews. One in the review folder is always used; without one there, the app takes the
most recently saved review in the work folder or next to the film. Reviews are not moved, and an edit is saved where the
review was found.

### Kept film audio

Decoding the sound of a film takes minutes, and the analysis, the crude lines, the mute repair and **Check mutes**
all need it. The first of them keeps the decoded speech-quality audio (16 kHz, every channel) and the others open it.
Two hours take about 0.7 GB for a stereo track, 1.6 GB for 5.1 and 2.1 GB for 7.1. When the limit is reached, the audio
used longest ago is removed. A film that was replaced is decoded again. If the folder is full or cannot be written,
everything works as before, only slower. You can delete the folder whenever no job is running.

## Rendering

| Variable | What it does |
| --- | --- |
| `CLEANFILTER_PICTURE` | `1080p-sdr` (default), `4k-sdr`, `4k-hdr`, `original` |
| `CLEANFILTER_SOUND` | `both` (default), `stereo`, `5.1`, `original` |
| `CLEANFILTER_LOUDNESS` | `off` (default), `clearer`, `night` |
| `CLEANFILTER_CUTS` | `blank` (default) or `splice` |
| `CLEANFILTER_GPU_CONVERT` | `0` converts the picture on the CPU |
| `CLEANFILTER_VAAPI_DEVICE` | Device for Intel or AMD encoding |
| `CLEANFILTER_LOUD_DB` | Level above which a shouted word silences every channel (`-21`; `0` turns it off) |
| `CLEANFILTER_DUCK_DB` | Also lower the other channels by this many dB during a mute (`0`) |
| `CLEANFILTER_CARD_FONT` | TrueType font for on-screen cards |

## Language and subtitles

| Variable | What it does |
| --- | --- |
| `CLEANFILTER_WHISPER_MODEL`, `CLEANFILTER_WHISPER_BACKEND` | See [Transcription engines](transcription.md) |
| `CLEANFILTER_WHISPERCPP_BIN` | Path of `whisper-cli` |
| `CLEANFILTER_PROFANITY_MODE` | `full` (default) or `guided` |
| `CLEANFILTER_CLOSE_PASS` | `0` turns off precise word timing |
| `CLEANFILTER_ALIGN_MODEL` | Local copy of the word-timing model |
| `CLEANFILTER_WORDLIST` | Path of the word list |
| `CLEANFILTER_SUBTITLE_STYLE` | `stars` (default), `clean`, `playful`, `remove` |
| `CLEANFILTER_SUBSTITUTIONS` | Path of the replacement-word list |

## Crude lines and card text

| Variable | What it does |
| --- | --- |
| `CLEANFILTER_LLM_KEY`, `CLEANFILTER_LLM_URL`, `CLEANFILTER_LLM_MODEL` | The [language model](../how-it-works/crude-lines.md). A key alone means DeepSeek |
| `CLEANFILTER_CRUDE_PROMPT`, `CLEANFILTER_CRUDE_TERMS` | Paths of the instructions and the term list |
| `CLEANFILTER_CRUDE_MUTE` | `words` (default) mutes only the crude words when they can be placed; `line` always mutes the whole line |
| `CLEANFILTER_CRUDE_DOWNLOAD` | `0` never downloads the local crude-line model |
| `CLEANFILTER_SUMMARY_MODEL` | `qwen3-4b` (default), `phi4-mini`, `qwen2.5-1.5b` |
| `CLEANFILTER_SUMMARY_DOWNLOAD` | `0` never downloads the card-text model |

## Picture detection and hardware

| Variable | What it does |
| --- | --- |
| `CLEANFILTER_NUDITY_MODEL` | `auto` (default), `320n`, `640m` |
| `CLEANFILTER_NUDENET_640M`, `CLEANFILTER_NUDENET_DOWNLOAD` | Path of the larger model; `0` never downloads it |
| `CLEANFILTER_HWDECODE` | `auto` (default), `cuda`, `cpu` |
| `CLEANFILTER_DEVICE` | `auto` (default), `cuda`, `cpu` |
| `CLEANFILTER_THREADS` | CPU threads |

## Plex and automation

| Variable | What it does |
| --- | --- |
| `PLEX_URL`, `PLEX_TOKEN` | Connect [Plex](../guide/plex.md) without signing in |
| `CLEANFILTER_AUTO_INTERVAL` | Seconds between checks for new files (`120`) |

## Files you can edit

These are in the config folder:

| File | What it holds |
| --- | --- |
| `profanity.txt` | The word list, by strength |
| `subtitle-substitutions.txt` | Replacement words for subtitles |
| `crude-prompt.txt`, `crude-terms.txt` | What counts as a crude line |
| `scene-prompts.txt` | What counts as a sex scene |
