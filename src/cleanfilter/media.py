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


_LOSSLESS = {"truehd", "mlp", "flac", "pcm_s16le", "pcm_s24le", "pcm_s16be", "pcm_s24be", "pcm_bluray"}
_NOT_MAIN = ("commentary", "description", "descriptive", "narrat", "visually impaired")


def pick_audio_stream(path: str | Path, log=None) -> int:
    """Index (among the audio streams) of the main English soundtrack.

    Skips commentary / audio-description tracks and tracks tagged with another language, then prefers
    more channels, a lossless codec and a higher bit rate; ties go to the first. Needed because the
    first audio stream is not always the film: a Deadpool & Wolverine remux lists an unrelated
    low-bit-rate 5.1 track first and the real TrueHD 7.1 mix second.
    """
    auds = streams(path, "audio")
    if len(auds) <= 1:
        return 0

    def score(i_s):
        i, s = i_s
        tags = {k.lower(): str(v).lower() for k, v in (s.get("tags") or {}).items()}
        title = tags.get("title", "")
        disp = s.get("disposition") or {}
        lang = tags.get("language", "")
        bad = any(k in title for k in _NOT_MAIN) or disp.get("comment") or disp.get("visual_impaired")
        foreign = lang not in ("", "und", "eng", "en", "english")
        try:
            br = int(s.get("bit_rate") or 0)
        except ValueError:
            br = 0
        return (not bad, not foreign, int(s.get("channels") or 0), s.get("codec_name") in _LOSSLESS, br, -i)

    best = max(enumerate(auds), key=score)[0]
    if log is not None and best != 0:
        s = auds[best]
        print(f"[audio] using audio stream {best} ({s.get('codec_name')} {s.get('channels')} ch) "
              f"instead of stream 0", file=log, flush=True)
    return best
