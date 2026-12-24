"""Compute-device detection for inference (CUDA when usable, else CPU)."""
from __future__ import annotations

import functools
import glob
import os
import shutil
import subprocess
import sys

# Minimum GPU compute capability each bundled library can run on.
# * ctranslate2 (faster-whisper) PyPI wheels ship cubins for sm_53 and newer only,
#   so compute capability 5.0/5.2 GPUs (Maxwell such as the Quadro M4000, sm_52) use the CPU.
# * The pinned onnxruntime-gpu 1.20.x ships sm_52 cubins (1.21+ dropped Maxwell),
#   so NudeNet can use GPUs from sm_52 up.
MIN_CC_WHISPER = (5, 3)
MIN_CC_ONNX = (5, 2)


@functools.lru_cache(maxsize=None)
def cuda_available() -> bool:
    """True if an NVIDIA GPU is visible (nvidia-smi works or /dev/nvidia* exists)."""
    if glob.glob("/dev/nvidia[0-9]*"):
        if shutil.which("nvidia-smi"):
            try:
                return subprocess.run(["nvidia-smi", "-L"], capture_output=True, timeout=10).returncode == 0
            except Exception:
                return True
        return True
    if shutil.which("nvidia-smi"):
        try:
            return subprocess.run(["nvidia-smi", "-L"], capture_output=True, timeout=10).returncode == 0
        except Exception:
            return False
    return False


@functools.lru_cache(maxsize=None)
def compute_capability() -> tuple[int, int] | None:
    """Compute capability of the first visible NVIDIA GPU, e.g. (5, 2), or None if unknown."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        first = out.stdout.strip().splitlines()[0].strip()
        major, minor = first.split(".")
        return int(major), int(minor)
    except Exception:
        return None


@functools.lru_cache(maxsize=None)
def gpu_name() -> str | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip().splitlines()[0].strip() or None
    except Exception:
        return None


def _cc_ok(min_cc: tuple[int, int], kind: str) -> bool:
    cc = compute_capability()
    if cc is None or cc >= min_cc:
        return True
    print(f"note: GPU compute capability {cc[0]}.{cc[1]} is below {min_cc[0]}.{min_cc[1]}; "
          f"{kind} cannot use this graphics card", file=sys.stderr)
    return False


@functools.lru_cache(maxsize=None)
def whisper_cuda_available() -> bool:
    if not cuda_available():
        return False
    if not _cc_ok(MIN_CC_WHISPER, "the faster-whisper engine"):
        return False
    try:
        import ctranslate2
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


@functools.lru_cache(maxsize=None)
def preload_onnx_dlls() -> None:
    """Make onnxruntime-gpu find the CUDA/cuDNN libraries it needs.

    On Windows (and with pip-installed ``nvidia-*`` wheels) the CUDA DLLs are not on the DLL
    search path; ``onnxruntime.preload_dlls()`` (onnxruntime 1.21+) loads them from the
    ``nvidia-*`` packages or the CUDA toolkit. A no-op where it is missing or not needed.
    """
    try:
        import onnxruntime as ort
        fn = getattr(ort, "preload_dlls", None)
        if fn:
            fn()
    except Exception:
        pass


@functools.lru_cache(maxsize=None)
def onnx_cuda_available() -> bool:
    if not cuda_available():
        return False
    if not _cc_ok(MIN_CC_ONNX, "NudeNet"):
        return False
    try:
        import onnxruntime as ort
        preload_onnx_dlls()
        return "CUDAExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False


def pick(pref: str, kind: str) -> str:
    """pref: auto | cpu | cuda. Returns 'cuda' or 'cpu'."""
    pref = (pref or os.environ.get("CLEANFILTER_DEVICE", "auto")).lower()
    if pref == "cpu":
        return "cpu"
    ok = whisper_cuda_available() if kind == "whisper" else onnx_cuda_available()
    if pref == "cuda" and not ok:
        print(f"warning: CUDA requested for {kind} but not usable; falling back to CPU", file=sys.stderr)
    return "cuda" if ok else "cpu"


def summary() -> dict:
    return {"nvidia_gpu": cuda_available(), "gpu_name": gpu_name() if cuda_available() else None,
            "compute_capability": ".".join(map(str, compute_capability())) if compute_capability() else None,
            "whisper_cuda": whisper_cuda_available(),
            "onnx_cuda": onnx_cuda_available(),
            "dri": sorted(glob.glob("/dev/dri/*"))}
