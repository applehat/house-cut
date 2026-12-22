# Docker images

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

## Video decoding on the GPU

Frame sampling uses NVIDIA NVDEC (`ffmpeg -hwaccel cuda`) when an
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

## Bridge cards in Docker

The images include the DejaVu font (`fonts-dejavu-core`, about
3 MB) for card text; `tokenizers` (also used by the crude-sentence model) and onnxruntime run
the summary model. The summary model itself is not in the image: about 4 GB is downloaded into
`/config/models/summary` the first time someone presses **Write summary** or runs `summarize`
(sha256-checked; `CLEANFILTER_SUMMARY_DOWNLOAD=0` turns this off, and cards then say "Scene
removed." unless you type text).
