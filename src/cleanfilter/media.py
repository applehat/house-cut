"""Small ffprobe/ffmpeg helpers."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path


def require_tools() -> None:
    for t in ("ffmpeg", "ffprobe"):
        if not shutil.which(t):
            raise SystemExit(f"{t} not found on PATH; install FFmpeg first.")


def probe(path: str | Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout
    return json.loads(out)


def duration(path: str | Path) -> float:
    info = probe(path)
    d = info.get("format", {}).get("duration")
    if d is None:
        for s in info.get("streams", []):
            if s.get("duration"):
                d = s["duration"]
                break
    return float(d) if d is not None else 0.0


def streams(path: str | Path, kind: str) -> list[dict]:
    return [s for s in probe(path).get("streams", []) if s.get("codec_type") == kind]
