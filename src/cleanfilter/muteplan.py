"""The automatic "every channel or only the dialogue channel" choice of each mute, kept in the review file.

`centre.plan` decides it from the audio. The decision is stored on the segment, so the review screen can
show what will really happen and why, and the preview, the mute check and the render all use the same one:

  "mute_auto": {"all": bool,        silence every channel (true) or the dialogue channel only
                "why": "shouted" | "heard" | "spoken",
                "music": bool,      loud music or effects play in the other channels here (a tag, not a reason)
                "listened": bool,   the other channels were transcribed to look for the word there
                "at": [start, end]} the edges it was made for

The reviewer's own choice (`mute_all` true / false) always wins over it. The review also carries
"mute_plan": {"stream", "layout", "centre"}: the audio track the decisions are for, and whether that track
has a dialogue channel at all (a stereo track has none: every mute there silences everything).
"""
from __future__ import annotations

import sys
from pathlib import Path

from . import media

VISUAL = ("nudity", "sex scene")
EDGE = 0.25    # a segment moved by more than this needs a new decision


def _valid(s: dict) -> dict | None:
    """The segment's stored decision, or None when there is none or the segment has been moved since."""
    d = s.get("mute_auto")
    if not isinstance(d, dict) or "all" not in d:
        return None
    at = d.get("at") or [s["start"], s["end"]]
    if abs(float(at[0]) - float(s["start"])) > EDGE or abs(float(at[1]) - float(s["end"])) > EDGE:
        return None
    return d


def wants_plan(s: dict) -> bool:
    """Segments that can become a mute: everything but pictures, unless it is one now."""
    return s.get("action") == "mute" or (s.get("category") or "manual") not in (*VISUAL, "manual")


def auto_spans(segs: list[dict]) -> list[dict]:
    """The stored decisions as spans for `centre.plan`: every-channel spans, and dialogue-only ones
    ("centre_only") where the other channels were already listened to. Segments the reviewer set
    themselves, and those that still have to be listened to, are left out."""
    out = []
    for s in segs:
        if s.get("action") != "mute" or s.get("mute_all") is not None:
            continue
        d = _valid(s)
        if d is None or not (d["all"] or d.get("listened")):
            continue
        out.append({"start": float(s["start"]), "end": float(s["end"]),
                    **({"why": d.get("why")} if d["all"] else {"centre_only": True})})
    return out


def _drop_other_track(doc: dict, stream) -> None:
    """Decisions made from another audio track do not count."""
    if (doc.get("mute_plan") or {}).get("stream") != stream:
        for s in doc.get("segments", []):
            s.pop("mute_auto", None)


def ensure(video: Path, doc: dict, *, transcribe: bool, stream: int | None = None, log=sys.stderr,
           reader=None, muted_only: bool = False, threshold_db: float | None = None,
           scratch: str | Path | None = None) -> dict[str, dict]:
    """Decide the segments of a review that have no decision yet (with `transcribe`, also those whose other
    channels were never listened to). Changes `doc`; returns the new decisions by segment id.
    scratch: a folder to decode the track into when no earlier step kept it; without it (and without a
    `reader`) each mute is then read from the film on its own."""
    from . import centre
    auds = [s for s in media.probe(video)["streams"] if s["codec_type"] == "audio"]
    if not auds:
        return {}
    info = doc.get("mute_plan") or {}
    if stream is None:
        stream = info.get("stream")
    if stream is None or not 0 <= stream < len(auds):
        stream = media.pick_audio_stream(video, language=(doc.get("analysis") or {}).get("language") or "en")
    _drop_other_track(doc, stream)
    lay = media.layout_of(auds[stream])
    centred = lay.get("centre") is not None and bool(lay.get("ffmpeg_layout"))
    doc["mute_plan"] = {"stream": stream, "layout": lay.get("layout") or None, "centre": centred}
    if not centred:
        return {}
    todo = []
    for s in doc.get("segments", []):
        if not wants_plan(s) or (muted_only and (s.get("action") != "mute" or s.get("mute_all") is not None)):
            continue
        d = _valid(s)
        if d is None or (transcribe and not d["all"] and not d.get("listened")):
            todo.append(s)
    if not todo:
        return {}
    print(f"[centre] audio stream {stream} ({lay.get('layout')}): deciding {len(todo)} mutes", file=log, flush=True)
    kw = {} if threshold_db is None else {"threshold_db": threshold_db}
    own = None
    if reader is None and scratch is not None:
        from .audiocache import LazyReader
        reader = own = LazyReader(video, stream, scratch, log)
    try:
        pl = centre.plan(video, stream, [{"start": float(s["start"]), "end": float(s["end"])} for s in todo], lay=lay,
                         transcribe=transcribe, log=log, reader=reader, **kw)
    finally:
        if own is not None:
            own.close()
    got = {(w["start"], w["end"]): w for w in pl["windows"]}
    out = {}
    for s in todo:
        a, b = float(s["start"]), float(s["end"])
        w = got.get((a, b), {})
        kind = w.get("kind")
        s["mute_auto"] = {"all": bool(kind), "why": kind or "spoken", "music": bool(w.get("music")),
                          "listened": bool(pl["transcribed"]) or kind == "heard", "at": [a, b]}
        out[s.get("id")] = s["mute_auto"]
    return out


def saved_form(doc: dict) -> dict:
    """The decisions of a finished analysis, to be used again by the next one of the same film."""
    return {**(doc.get("mute_plan") or {}), "loud_db": _loud(),
            "decisions": [s["mute_auto"] for s in doc.get("segments", []) if isinstance(s.get("mute_auto"), dict)]}


def _loud() -> float:
    from .centre import loud_db
    return loud_db()


def restore(doc: dict, saved: dict | None) -> int:
    """Give the segments of a new analysis the decisions an earlier one made for exactly these edges on the same
    track. Returns how many got one."""
    if not saved or saved.get("stream") is None or saved.get("loud_db") != _loud():
        return 0
    by = {tuple(d["at"]): d for d in saved.get("decisions") or [] if d.get("at")}
    doc["mute_plan"] = {k: saved.get(k) for k in ("stream", "layout", "centre")}
    n = 0
    for s in doc.get("segments", []):
        d = by.get((float(s["start"]), float(s["end"])))
        if d is not None and wants_plan(s):
            s["mute_auto"] = dict(d)
            n += 1
    return n


def keep_newer(old: list[dict], new: list[dict]) -> None:
    """Carry decisions over from the stored segments into segments the browser sent: a check or a render
    may have made (or completed) them after the page was loaded."""
    by_id = {s.get("id"): s for s in old}
    for s in new:
        o = by_id.get(s.get("id"))
        d = o.get("mute_auto") if o else None
        if not isinstance(d, dict):
            continue
        cur = s.get("mute_auto")
        if not isinstance(cur, dict) or (d.get("listened") and not cur.get("listened")):
            if _valid({"start": s["start"], "end": s["end"], "mute_auto": d}):
                s["mute_auto"] = d


def without(segs: list[dict]) -> list[dict]:
    """Segments without the decisions: those are measurements, not edits, and never undo an approval."""
    return [{k: v for k, v in s.items() if k != "mute_auto"} for s in segs]


def record(review_path: Path, doc: dict, decisions: dict[str, dict]) -> None:
    """Write new decisions into the review file as it is now (it may have been edited in the meantime)."""
    from .segments import read_json, write_json
    now = read_json(review_path)
    if not decisions and now.get("mute_plan") == doc.get("mute_plan"):
        return
    _drop_other_track(now, (doc.get("mute_plan") or {}).get("stream"))
    now["mute_plan"] = doc.get("mute_plan")
    for s in now.get("segments", []):
        d = decisions.get(s.get("id"))
        if d and _valid({"start": s["start"], "end": s["end"], "mute_auto": d}):
            s["mute_auto"] = d
    write_json(review_path, now)
