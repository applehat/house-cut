# Windows with an NVIDIA GPU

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

## Checking that the GPU is used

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
