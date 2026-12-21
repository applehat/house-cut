"""Review-first workflow: one segments JSON per movie.

Schema "cleanfilter-review" v1 (stable; a future web review UI reads/writes this):

{
  "schema": "cleanfilter-review",
  "version": 1,
  "status": "pending_review" | "approved",
  "video": {"path": ..., "name": ..., "duration": ..., "size": ..., "mtime": ...},
  "created_at": ISO-8601, "updated_at": ISO-8601,
  "approved_at": ISO-8601 | null, "approved_by": str | null,
  "analysis": {detector settings, timings, tiers, policy...},
  "segments": [
    {"id": "s0001", "start": 12.34, "end": 12.98,
     "action": "mute" | "cut" | "blur" | "keep",
     "suggested_action": same as action at analysis time,
     "category": "profanity" | "nudity",
     "confidence": 0.0-1.0, "reason": "human readable",
     "label": ..., "tier": ..., "samples": [{"t":..,"boxes":[[x1,y1,x2,y2,class,score],..]}] (blur/nudity only),
     "confirmed": bool (nudity only; false = seen in too few nearby frames, suggested "keep"),
     "confirm": {frames, hit_frames, window, best_track, person_frames, ...} (nudity only),
     "treatment": "bridge" | "plain" | "obscure" (cut only; absent = default: bridge for "sex scene"
                  and cuts of 5 s or more, else plain; "obscure" is reserved and renders as bridge),
     "card_text": "one or two sentences shown on the bridge card" (cut only; empty = "Scene removed."),
     "card_source": "model:<name>" when the text was written by the summary model}
  ],
  "transcript": [{"start", "end", "text"}, ...] (optional: Whisper segments, used for card summaries
                and to keep cut edges out of dialogue)
}

Reviewers change "action" (e.g. to "keep" to ignore a false positive) or times.
Times are seconds on the ORIGINAL timeline. Segment ids are stable within a file.
"""
from __future__ import annotations

import datetime as _dt
import os
from pathlib import Path

from .cutplan import TREATMENTS
from .segments import read_json, write_json

SCHEMA = "cleanfilter-review"
VERSION = 1
ACTIONS = ("mute", "cut", "blur", "keep")
STATUSES = ("pending_review", "approved")


def now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def review_path_for(video: Path, review_dir: Path | None = None) -> Path:
    d = review_dir or video.parent
    return d / f"{video.stem}.cleanfilter.json"


def _video_info(video: Path, duration: float) -> dict:
    st = video.stat()
    return {"path": str(video.resolve()), "name": video.name, "duration": round(duration, 3),
            "size": st.st_size, "mtime": int(st.st_mtime)}


def build(video: Path, prof: dict | None, nud: dict | None, analysis: dict | None = None) -> dict:
    segs: list[dict] = []
    duration = 0.0
    if prof:
        duration = max(duration, float(prof.get("duration") or 0))
        src = prof.get("source")
        for s in prof.get("segments", []):
            conf = s.get("confidence", 0.6 if src == "subtitles" else 0.8)
            if src == "subtitles":
                conf = min(conf, 0.6)  # subtitle timing is estimated
            reason = f"{s.get('tier', '?')} language: \"{s.get('label', '')}\" ({src})"
            if s.get("subtitle_only"):
                conf = 0.4
                reason = (f"{s.get('tier', '?')} language: \"{s.get('label', '')}\" (subtitles only; "
                          "Whisper did not hear it here - check)")
            if s.get("source") == "centre":
                reason = (f"{s.get('tier', '?')} language: \"{s.get('label', '')}\" (heard in the "
                          "centre-channel pass only)")
            segs.append({
                "start": s["start"], "end": s["end"], "action": "mute", "category": "profanity",
                "confidence": round(float(conf), 3),
                "reason": reason,
                "label": s.get("label"), "tier": s.get("tier"),
                "source": s.get("source") or ("subtitles" if src == "subtitles" else "whisper"),
            })
    if nud:
        duration = max(duration, float(nud.get("duration") or 0))
        for s in nud.get("segments", []):
            a = s.get("action")
            act = "keep" if a == "keep" else "cut" if a in ("skip", "cut") else "blur"
            if s.get("confirmed") is False:
                reason = f"nudity (unconfirmed): {s.get('label', '')}; {s.get('policy_reason', '')}"
            else:
                cf = s.get("confirm")
                cf = cf[0] if isinstance(cf, list) and cf else cf
                seen = ""
                if isinstance(cf, dict) and cf.get("frames"):
                    seen = f"; confirmed in {cf.get('hit_frames')} of {cf.get('frames')} dense frames"
                elif isinstance(cf, dict) and cf.get("skipped"):
                    seen = f"; {cf['skipped']}"
                reason = (f"nudity: {s.get('label', '')} ({s.get('hits', 1)} sampled frames{seen}); "
                          f"policy: {s.get('policy_reason', '')}")
            d = {
                "start": s["start"], "end": s["end"], "action": act, "category": "nudity",
                "confidence": round(float(s.get("score", 0.5)), 3),
                "reason": reason,
                "label": s.get("label"),
            }
            if "confirmed" in s:
                d["confirmed"] = bool(s["confirmed"])
            if s.get("confirm"):
                d["confirm"] = s["confirm"]
            if s.get("samples"):
                d["samples"] = s["samples"]
            segs.append(d)
    segs.sort(key=lambda s: (s["start"], s["end"]))
    for i, s in enumerate(segs, 1):
        s["id"] = f"s{i:04d}"
        s["suggested_action"] = s["action"]
        s["start"], s["end"] = round(float(s["start"]), 3), round(float(s["end"]), 3)
    # stable key order
    order = ["id", "start", "end", "action", "suggested_action", "category", "confidence", "reason",
             "label", "tier", "source", "confirmed", "confirm", "samples"]
    segs = [{k: s[k] for k in order if k in s} for s in segs]
    t = now()
    return {
        "schema": SCHEMA, "version": VERSION, "status": "pending_review",
        "video": _video_info(video, duration),
        "created_at": t, "updated_at": t, "approved_at": None, "approved_by": None,
        "analysis": analysis or {},
        "segments": segs,
    }


def validate(doc: dict) -> list[str]:
    errs = []
    if doc.get("schema") != SCHEMA:
        errs.append(f"not a {SCHEMA} file")
    if doc.get("status") not in STATUSES:
        errs.append(f"bad status {doc.get('status')!r}")
    ids = set()
    for s in doc.get("segments", []):
        sid = s.get("id")
        if sid in ids:
            errs.append(f"duplicate id {sid}")
        ids.add(sid)
        if s.get("action") not in ACTIONS:
            errs.append(f"{sid}: bad action {s.get('action')!r} (allowed: {', '.join(ACTIONS)})")
        if s.get("treatment") not in (None, "", *TREATMENTS):
            errs.append(f"{sid}: bad treatment {s.get('treatment')!r} (allowed: {', '.join(TREATMENTS)})")
        if s.get("card_text") is not None and not isinstance(s.get("card_text"), str):
            errs.append(f"{sid}: card_text must be text")
        try:
            if float(s["end"]) <= float(s["start"]) or float(s["start"]) < 0:
                errs.append(f"{sid}: bad time range {s.get('start')}-{s.get('end')}")
        except (KeyError, TypeError, ValueError):
            errs.append(f"{sid}: missing/invalid start/end")
    return errs


def save(path: Path, doc: dict) -> None:
    doc["updated_at"] = now()
    write_json(path, doc)


def approve(path: Path, by: str | None = None) -> dict:
    doc = read_json(path)
    errs = validate(doc)
    if errs:
        raise SystemExit("Cannot approve, review file has problems:\n  " + "\n  ".join(errs))
    doc["status"] = "approved"
    doc["approved_at"] = now()
    doc["approved_by"] = by or os.environ.get("USER") or "cli"
    save(path, doc)
    return doc


def to_render_segments(doc: dict) -> list[dict]:
    """Convert review segments to renderer segments (cut -> skip; keep -> dropped)."""
    out = []
    for s in doc.get("segments", []):
        a = s.get("action")
        if a == "keep":
            continue
        d = dict(s)
        d["action"] = {"cut": "skip", "skip": "skip"}.get(a, a)
        d["start"], d["end"] = float(s["start"]), float(s["end"])
        out.append(d)
    return out
