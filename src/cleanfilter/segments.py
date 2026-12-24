"""Segment helpers shared by detectors, EDL and renderer."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path


def merge(segs: list[dict], gap: float = 0.0) -> list[dict]:
    """Merge overlapping / near segments of the same action. Keeps labels."""
    if not segs:
        return []
    segs = sorted(segs, key=lambda s: (s["start"], s["end"]))
    out = [dict(segs[0])]
    for s in segs[1:]:
        last = out[-1]
        if s.get("action") == last.get("action") and s["start"] <= last["end"] + gap:
            last["end"] = max(last["end"], s["end"])
            for key in ("label", "tier", "reason"):
                if key in s and s.get(key) and s.get(key) not in str(last.get(key, "")).split(", "):
                    last[key] = f"{last[key]}, {s[key]}" if last.get(key) else s[key]
            if "confidence" in s and "confidence" in last:
                last["confidence"] = min(last["confidence"], s["confidence"])
            if "hits" in s or "hits" in last:
                last["hits"] = last.get("hits", 1) + s.get("hits", 1)
        else:
            out.append(dict(s))
    return out


def subtract(segs: list[dict], cutters: list[dict]) -> list[dict]:
    """Remove cutter ranges from segs (used to drop mutes that fall inside skips)."""
    res = []
    for s in segs:
        pieces = [(s["start"], s["end"])]
        for c in cutters:
            new = []
            for a, b in pieces:
                if c["end"] <= a or c["start"] >= b:
                    new.append((a, b))
                    continue
                if c["start"] > a:
                    new.append((a, c["start"]))
                if c["end"] < b:
                    new.append((c["end"], b))
            pieces = new
        for a, b in pieces:
            if b - a > 0.01:
                d = dict(s)
                d["start"], d["end"] = a, b
                res.append(d)
    return res


def clamp(segs: list[dict], dur: float) -> list[dict]:
    out = []
    for s in segs:
        a = max(0.0, float(s["start"]))
        b = min(dur, float(s["end"])) if dur > 0 else float(s["end"])
        if b > a:
            d = dict(s)
            d["start"], d["end"] = round(a, 3), round(b, 3)
            out.append(d)
    return out


def write_json(path: str | Path, data: dict) -> None:
    """Write the whole file or nothing: a job can be stopped at any moment, also while it saves a review."""
    path = Path(os.path.realpath(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    tmp = path.with_name(f".cleanfilter-{os.getpid()}-{threading.get_ident()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except OSError:     # the folder takes no new files, or Windows has the file open elsewhere
        path.write_text(text, encoding="utf-8")
    finally:
        tmp.unlink(missing_ok=True)


def read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fmt_ts(t: float) -> str:
    t = max(0.0, t)
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"
