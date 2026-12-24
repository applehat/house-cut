# Transcription engines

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

## Models

`--model` defaults to `large-v3-turbo` for whisper.cpp and `small` for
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

## Word timing

Audio is extracted with ffmpeg to 16 kHz mono WAV. whisper.cpp runs
with Silero VAD by default (`--no-vad` turns it off) to skip silence and reduce
hallucinations. With VAD, whisper.cpp decodes a shortened "speech only" timeline, and
the per-token timestamps in its JSON are on that timeline, so cleanfilter asks for one
word per segment (`-ml 1 -sow`) and uses the segment times, which whisper-cli maps back
to the original timeline. Without VAD it groups token timestamps into words. DTW token
timestamps (`--dtw`) are only used without VAD. The resulting words go through the same
wordlist matching, subtitle cross-check, padding and review JSON as faster-whisper.

Word-segment starts can include the silence before a word, so a mute can start up to
about a second early (usually in silence). The mute end stays close to faster-whisper's.

## Recording and comparison

The profanity JSON and the review JSON record
`backend`, `model`, `device`, VAD, and timings (seconds and seconds per minute of
video). To compare two analyses of the same title (profanity JSON or review JSON):

```bash
$CF compare-reviews run-small.cleanfilter.json run-turbo.cleanfilter.json
$CF compare-reviews a.json b.json --json
```

It lists backend, model, device and runtime per minute for each run, segments found by
only one run, and matched segments with start/end timing differences.

## Progress

Both backends print `[whisper-progress]` lines while transcribing, the picture scans print
`[nudity-progress]` and `[scenes-progress]`, and ffmpeg prints its `time=`. `jobsteps.py` turns these and the
result lines into the step list, the percentage and the time left of a [job](../guide/jobs.md). A changed log
line can leave a step without progress or result; `tests/test_jobs.py` holds a whole log of each kind.

`POST /api/jobs/{id}/cancel` stops a waiting or running job. It answers 409 when the job is already over.

## Older NVIDIA cards

* **Encoding** uses NVENC when available (`h264_nvenc` first), otherwise the CPU.
* **NudeNet** uses CUDA through onnxruntime-gpu 1.20 in the Docker image, which still includes
  Maxwell (sm_52) kernels. Newer onnxruntime-gpu releases dropped them. (The native Windows setup
  below uses a current onnxruntime-gpu, which needs a newer GPU.)
* **Whisper** has two engines. CTranslate2 (faster-whisper) wheels only include kernels
  for sm_53 and newer. whisper.cpp is built with CUDA for sm_52, sm_61, sm_75 and sm_86,
  so it runs Whisper on the GPU on Maxwell cards such as the Quadro M4000 too.
  See [Transcription backends](../reference/transcription.md) for how the backend is chosen.
  The job log shows how whisper.cpp initialised (`[whisper.cpp] ...` lines) and prints a
  warning if the GPU was requested but the run used the CPU, so a silent CPU fallback is visible.
* The CUDA 12.6 base image is used because CUDA 13 dropped Maxwell.
