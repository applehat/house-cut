<#
.SYNOPSIS
  Sets up Plex Clean Filter to analyse on an NVIDIA GPU on Windows.

.DESCRIPTION
  Creates <repo>\tools\ with
    * venv\        a Python 3.12 environment with the requirements, onnxruntime-gpu and the
                   pip-installed CUDA 13 / cuDNN 9 runtime libraries (no CUDA toolkit needed)
    * whispercpp\  the official whisper.cpp Windows CUDA build (MIT licence)
  Needs: uv (https://docs.astral.sh/uv/), ffmpeg + ffprobe on PATH, a recent NVIDIA driver.
  Run from the repo root:  powershell -ExecutionPolicy Bypass -File scripts\setup-windows-gpu.ps1
  Afterwards use  tools\cleanfilter.cmd <command>  (a wrapper that sets the environment).
#>
param(
  [string]$WhisperRelease = "b5907",
  [string]$WhisperAsset   = "whisper-bin-win-cuda-12.4.0-x64.zip",
  [string]$WhisperSha256  = "34f872ce724ca1ff0a4afca481853e5ee74250f8cb22153e499f953562846039"
)
$ErrorActionPreference = "Stop"
$repo  = Split-Path -Parent $PSScriptRoot
$tools = Join-Path $repo "tools"
New-Item -ItemType Directory -Force $tools | Out-Null

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { throw "uv not found; install from https://docs.astral.sh/uv/" }
foreach ($t in "ffmpeg","ffprobe","nvidia-smi") {
  if (-not (Get-Command $t -ErrorAction SilentlyContinue)) { throw "$t not found on PATH" }
}

# 1. Python environment. nudenet depends on plain onnxruntime, so replace it with onnxruntime-gpu
#    (both ship the same module). faster-whisper is left out: its CTranslate2 wheels need CUDA 12
#    libraries, and whisper.cpp (below) is the GPU transcription engine on Windows.
$venv = Join-Path $tools "venv"
$py   = Join-Path $venv "Scripts\python.exe"
if (-not (Test-Path $py)) { uv venv --python 3.12 $venv }
uv pip install --python $py nudenet opencv-python-headless numpy av fastapi uvicorn
uv pip uninstall --python $py onnxruntime
uv pip install --python $py --reinstall "onnxruntime-gpu[cuda,cudnn]"

# 2. whisper.cpp CUDA build
$wdir = Join-Path $tools "whispercpp"
if (-not (Test-Path (Join-Path $wdir "Release\whisper-cli.exe"))) {
  $zip = Join-Path $tools $WhisperAsset
  $url = "https://github.com/ggml-org/whisper.cpp/releases/download/$WhisperRelease/$WhisperAsset"
  Write-Host "downloading $url"
  Invoke-WebRequest $url -OutFile $zip
  $got = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower()
  if ($got -ne $WhisperSha256) { Remove-Item $zip; throw "sha256 mismatch for $WhisperAsset ($got)" }
  Expand-Archive $zip -DestinationPath $wdir -Force
  Remove-Item $zip
}

# 3. wrapper
$cmd = Join-Path $tools "cleanfilter.cmd"
@"
@echo off
rem Runs cleanfilter with the GPU environment from scripts\setup-windows-gpu.ps1
set "CLEANFILTER_WHISPERCPP_BIN=%~dp0whispercpp\Release\whisper-cli.exe"
set "PYTHONPATH=%~dp0..\src"
"%~dp0venv\Scripts\python.exe" -m cleanfilter %*
"@ | Set-Content -Encoding ASCII $cmd

Write-Host "`nDone. Check:  tools\cleanfilter.cmd info   (nvidia_gpu, whisper_cuda, onnx_cuda should be true)"
