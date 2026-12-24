"""Take the picture of an existing clean copy instead of encoding it again.

A render that encodes the picture takes half an hour for a film; a changed mute or subtitle does not touch the
picture at all. So every such render records what its picture was made from, and the next render of the same
output copies the video stream when all of that is the same and the file on disk is still the one recorded.

The records are in the config folder (``clean-copies.json``, by output path), not next to the clean copy: the
library stays free of extra files, and the config folder survives an update of the app or its container. A lost
or damaged record only means a full encode.

Timing: writing the subtitles into the MKV can move every stream by the audio encoder's priming (about 20 ms),
so the picture of a finished copy does not start where the encoder put it. The record holds the start in the main
pass (``start``), and the copied picture is moved back there; without that it slips later with every re-render.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

from . import media

FILE = "clean-copies.json"
KEEP = 2000          # newest records kept
# Raise this when the app draws the picture differently in a way the filters below do not show
# (blur masks, the text on a card or a blanked scene).
PICTURE_FORMAT = 1
MTIME_SLACK = 2.0    # seconds: some file systems and network shares round modification times
TIME_SLACK = 0.002   # the start of the copied picture against the full render
LENGTH_SLACK = 0.1

LABELS = {"format": "the app makes the picture differently now", "source": "the source film changed",
          "profile": "the picture profile changed", "encoder": "the encoder or its quality changed",
          "frame_rate": "the frame rate changed", "cuts": "the cuts or their cards changed",
          "blanks": "the blanked scenes changed", "blur": "the blurred scenes changed",
          "filters": "the picture is processed differently"}


def _file() -> Path:
    from .cli import config_dir
    return config_dir() / FILE


def identity(path: Path) -> dict:
    st = Path(path).stat()
    return {"size": st.st_size, "mtime": round(st.st_mtime, 3)}


def same_file(a: dict, b: dict) -> bool:
    return a.get("size") == b.get("size") and abs(float(a.get("mtime", 0)) - float(b.get("mtime", -1e9))) <= MTIME_SLACK


def digest(value) -> str:
    return hashlib.sha1(json.dumps(value, sort_keys=True).encode()).hexdigest()


def picture_key(source: dict, picture: str, encoder: list[str], fps: str, cuts: list, blanks: list[dict],
                blur: dict | None, filters: list[str]) -> dict:
    """Everything the encoded picture depends on. source: identity() of the film, taken before the render."""
    key = {"format": PICTURE_FORMAT, "source": source, "profile": picture, "encoder": list(encoder),
           "frame_rate": str(fps),
           "cuts": [[round(c.start, 3), round(c.end, 3), c.treatment] +
                    ([c.title, c.body, c.card_frames] if c.bridge else []) for c in cuts],
           "blanks": [[round(float(b["start"]), 3), round(float(b["end"]), 3)] for b in blanks],
           "blur": digest(blur) if blur else None, "filters": digest(filters)}
    return json.loads(json.dumps(key))


def _load() -> dict:
    try:
        d = json.loads(_file().read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _name(out: Path) -> str:
    return str(Path(out).resolve())


def video_facts(path: Path) -> dict:
    """What a file's (only) picture is: codec, size, start and length in seconds, and where the file starts."""
    info = media.probe(path)
    vs = [s for s in info.get("streams", []) if s.get("codec_type") == "video"
          and not (s.get("disposition") or {}).get("attached_pic")]
    if len(vs) != 1:
        raise ValueError(f"{len(vs)} video streams")
    v, fmt = vs[0], info.get("format", {})
    tag = next((str(x) for k, x in (v.get("tags") or {}).items() if k.upper() == "DURATION"), None)
    if tag:
        h, m, s = tag.split(":")
        end = int(h) * 3600 + int(m) * 60 + float(s)
    else:
        end = float(v.get("duration") or fmt.get("duration") or 0)
    start = float(v.get("start_time") or 0)
    return {"codec": v.get("codec_name"), "width": v.get("width"), "height": v.get("height"),
            "pix_fmt": v.get("pix_fmt"), "start": start, "length": round(end - start, 3),
            "file_start": float(fmt.get("start_time") or 0)}


def _differs(want: dict, got: dict) -> str | None:
    for k in ("codec", "width", "height", "pix_fmt"):
        if want.get(k) != got.get(k):
            return f"its {k} is {got.get(k)}, not {want.get(k)}"
    if abs(float(want["length"]) - got["length"]) > LENGTH_SLACK:
        return f"its picture is {got['length']:.2f} s long, not {float(want['length']):.2f} s"
    return None


def find(out: Path, key: dict) -> tuple[dict | None, str]:
    """({"path", "offset", "video"}, "") when the clean copy at `out` has exactly the picture `key` describes, else
    (None, why not). offset: seconds to move the copied picture by (ffmpeg's -itsoffset)."""
    rec = _load().get(_name(out))
    if not isinstance(rec, dict):
        return None, "there is no record of how the existing clean copy's picture was made"
    try:
        old = rec["key"]
        for k, why in LABELS.items():
            same = same_file(old.get(k) or {}, key[k]) if k == "source" else old.get(k) == key[k]
            if not same:
                return None, why
        if not same_file(rec["output"], identity(out)):
            return None, "the existing clean copy is not the file this app wrote"
        want, got = rec["video"], video_facts(out)
        why = _differs(want, got)
        if why:
            return None, f"the existing clean copy looks wrong ({why})"
        # ffmpeg starts every input at zero, so the file's own start is already taken off
        return {"path": Path(out), "video": want,
                "offset": float(want["start"]) - (got["start"] - got["file_start"])}, ""
    except Exception as e:  # noqa: BLE001 - unreadable copy, damaged record: encode as always
        return None, f"the existing clean copy or its record cannot be read ({type(e).__name__})"


def check(new: Path, want: dict) -> str | None:
    """What is wrong with the picture of a main pass that copied it (None: it is where the full render had it)."""
    try:
        got = video_facts(new)
    except Exception as e:  # noqa: BLE001
        return f"the result cannot be read ({type(e).__name__})"
    if abs(got["start"] - float(want["start"])) > TIME_SLACK:
        return f"the picture starts at {got['start']:.3f} s, not {float(want['start']):.3f} s"
    return _differs(want, got)


def record(out: Path, key: dict, video: dict, log=None) -> None:
    """Remember what the picture of the finished copy at `out` was made from. Never raises."""
    tmp = None
    try:
        f = _file()
        f.parent.mkdir(parents=True, exist_ok=True)
        d = _load()
        d.pop(_name(out), None)
        d[_name(out)] = {"output": identity(out), "key": key, "video": video}
        fd, tmp = tempfile.mkstemp(dir=f.parent, prefix=".clean-copies-", suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as h:
            json.dump(dict(list(d.items())[-KEEP:]), h, indent=1)
        os.replace(tmp, f)
    except Exception as e:  # noqa: BLE001
        if tmp:
            Path(tmp).unlink(missing_ok=True)
        if log is not None:
            print(f"[picture] could not remember how this picture was made ({e}); the next render encodes it again",
                  file=log, flush=True)
