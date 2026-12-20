"""Video encoder selection: NVENC / QSV / VAAPI when they actually work, else software."""
from __future__ import annotations

import functools
import os
import subprocess

VAAPI_DEVICE = os.environ.get("CLEANFILTER_VAAPI_DEVICE", "/dev/dri/renderD128")


@functools.lru_cache(maxsize=None)
def works(encoder: str) -> bool:
    """Try a tiny real encode; an encoder listed by ffmpeg may still lack hardware."""
    cmd = ["ffmpeg", "-hide_banner", "-v", "error"]
    vf = []
    if encoder.endswith("_vaapi"):
        if not os.path.exists(VAAPI_DEVICE):
            return False
        cmd += ["-vaapi_device", VAAPI_DEVICE]
        vf = ["-vf", "format=nv12,hwupload"]
    cmd += ["-f", "lavfi", "-i", "testsrc2=size=256x256:rate=10", "-frames:v", "3", *vf,
            "-c:v", encoder, "-f", "null", "-"]
    try:
        return subprocess.run(cmd, capture_output=True, timeout=30).returncode == 0
    except Exception:
        return False


def candidates(codec: str, pref: str) -> list[str]:
    hw = {"nvenc": [f"{codec}_nvenc"], "qsv": [f"{codec}_qsv"], "vaapi": [f"{codec}_vaapi"],
          "auto": [f"{codec}_nvenc", f"{codec}_qsv", f"{codec}_vaapi"]}
    return hw.get(pref, [])


def choose(source_codec: str | None, pref: str = "auto", out_codec: str = "auto") -> dict:
    """Return {"encoder", "codec", "pre_filters": [...], "args": [...], "hw": bool}."""
    if out_codec == "auto":
        codec = "hevc" if source_codec == "hevc" else "h264"
    else:
        codec = out_codec
    if pref != "software":
        for enc in candidates(codec, pref):
            if works(enc):
                pre = ["format=nv12", "hwupload"] if enc.endswith("_vaapi") else []
                args = []
                if enc.endswith("_nvenc"):
                    args = ["-preset", "p5", "-rc", "vbr", "-cq", "21", "-b:v", "0"]
                elif enc.endswith("_qsv"):
                    args = ["-preset", "medium", "-global_quality", "21"]
                else:
                    args = ["-qp", "21"]
                return {"encoder": enc, "codec": codec, "pre_filters": pre, "args": args, "hw": True}
    if codec == "hevc" and pref != "software" and works("h264_nvenc"):
        # e.g. Maxwell GM204 has NVENC for H.264 but no HEVC encoding
        return {"encoder": "h264_nvenc", "codec": "h264", "pre_filters": [],
                "args": ["-preset", "p5", "-rc", "vbr", "-cq", "21", "-b:v", "0"], "hw": True}
    if codec == "hevc":
        return {"encoder": "libx265", "codec": "hevc", "pre_filters": [],
                "args": ["-crf", "20", "-preset", "medium", "-x265-params", "log-level=error", "-tag:v", "hvc1"],
                "hw": False}
    return {"encoder": "libx264", "codec": "h264", "pre_filters": [],
            "args": ["-crf", "18", "-preset", "medium"], "hw": False}


def input_args(choice: dict) -> list[str]:
    if choice["encoder"].endswith("_vaapi"):
        return ["-vaapi_device", VAAPI_DEVICE]
    return []
