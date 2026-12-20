"""EDL (Kodi/MPC-HC style) + combined review JSON.

EDL line format:  <start_seconds> <end_seconds> <action>
  action 0 = cut (skip), 1 = mute, 2 = scene marker, 3 = commercial break
  action 4 = blur (cleanfilter extension; blur boxes live only in the JSON)
Lines starting with '#' are comments (our writer adds labels there).

The combined JSON is the human-editable master: each segment has
start, end, action (mute | skip | blur), enabled (true/false) and, for blur,
samples[] with normalised boxes. The .edl is a plain-text companion view.
"""
from __future__ import annotations

from pathlib import Path

from .segments import clamp, merge, read_json, subtract, fmt_ts

ACTION_CODE = {"skip": 0, "cut": 0, "mute": 1, "blur": 4}
CODE_ACTION = {0: "skip", 1: "mute", 4: "blur"}
VALID = ("mute", "skip", "blur")


def _norm_action(a: str | None, default: str) -> str | None:
    a = a or default
    if a == "cut":
        a = "skip"
    return a if a in VALID else None


def collect(inputs: list[str]) -> tuple[list[dict], float]:
    segs: list[dict] = []
    dur = 0.0
    for p in inputs:
        data = read_json(p)
        dur = max(dur, float(data.get("duration") or 0))
        default_action = "mute" if data.get("type") == "profanity" else "skip"
        for s in data.get("segments", []):
            if s.get("enabled", True) is False:
                continue
            d = dict(s)
            a = _norm_action(d.get("action"), default_action)
            if a is None:
                continue
            d["action"] = a
            segs.append(d)
    return segs, dur


def _subtract_visual(segs: list[dict], cutters: list[dict]) -> list[dict]:
    """Trim blur segments out of cut ranges, keeping their samples."""
    trimmed = subtract([{k: v for k, v in s.items() if k != "samples"} for s in segs], cutters)
    out = []
    for t in trimmed:
        src = next(s for s in segs if s["start"] <= t["start"] + 1e-6 and s["end"] >= t["end"] - 1e-6
                   and s.get("label") == t.get("label")) if segs else None
        d = dict(t)
        if src and "samples" in src:
            d["samples"] = src["samples"]
        out.append(d)
    return out


def combine(inputs: list[str], mute_gap: float = 0.05, skip_gap: float = 0.0,
            video: str | None = None) -> dict:
    segs, dur = collect(inputs)
    skips = merge([s for s in segs if s["action"] == "skip"], gap=skip_gap)
    for s in skips:
        s.pop("samples", None)
    blurs = [s for s in segs if s["action"] == "blur"]
    blurs = _subtract_visual(blurs, skips) if skips else blurs
    mutes = merge([s for s in segs if s["action"] == "mute"], gap=mute_gap)
    mutes = subtract(mutes, skips)
    out = sorted(skips + blurs + mutes, key=lambda s: (s["start"], s["action"]))
    if dur:
        kept = []
        for s in out:
            c = clamp([s], dur)
            if c:
                c[0].update({k: v for k, v in s.items() if k not in c[0]})
                kept.append(c[0])
        out = kept
    for s in out:
        s["enabled"] = True
        s["start"] = round(s["start"], 3)
        s["end"] = round(s["end"], 3)
    return {"type": "combined", "video": video, "duration": round(dur, 3) if dur else None,
            "sources": [str(p) for p in inputs],
            "actions": {"mute": "silence audio", "skip": "cut range out", "blur": "blur boxes in samples"},
            "segments": out}


def write_edl(path: str | Path, combined: dict) -> None:
    lines = ["# cleanfilter EDL - <start_s> <end_s> <action>; 0=cut/skip 1=mute 4=blur",
             "# The JSON next to this file is the editable master (it also holds blur boxes).",
             "# Edit times/actions or delete lines to change the result, then run: cleanfilter render <video> --edl <file.json|.edl>"]
    for s in combined["segments"]:
        if s.get("enabled", True) is False:
            continue
        label = ", ".join(str(s[k]) for k in ("reason", "tier", "label") if s.get(k))
        lines.append(f"# {s['action']} {fmt_ts(s['start'])} -> {fmt_ts(s['end'])}  {label}".rstrip())
        lines.append(f"{s['start']:.3f}\t{s['end']:.3f}\t{ACTION_CODE[s['action']]}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_edl(path: str | Path) -> list[dict]:
    segs = []
    for ln in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        parts = ln.replace(",", " ").split()
        if len(parts) < 3:
            continue
        try:
            a, b, act = float(parts[0]), float(parts[1]), int(float(parts[2]))
        except ValueError:
            continue
        if act not in CODE_ACTION:
            continue
        if b > a:
            segs.append({"start": a, "end": b, "action": CODE_ACTION[act]})
    return segs


def load_segments(path: str | Path) -> list[dict]:
    """Load segments from .edl or combined/detector .json (respecting enabled=false)."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        data = read_json(path)
        default = "mute" if data.get("type") == "profanity" else "skip"
        segs = []
        for s in data.get("segments", []):
            if s.get("enabled", True) is False:
                continue
            a = _norm_action(s.get("action"), default)
            if a is None:
                continue
            d = dict(s)
            d["start"], d["end"], d["action"] = float(s["start"]), float(s["end"]), a
            segs.append(d)
        return segs
    return read_edl(path)
