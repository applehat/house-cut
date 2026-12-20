"""Compare two analysis results (review JSON or profanity detector JSON) of the same title."""
from __future__ import annotations

import re
from pathlib import Path

from .wordlist import normalize


def _label_key(seg: dict) -> str:
    return " ".join(normalize(t) for t in str(seg.get("label") or seg.get("matched") or "").split())


def _profanity_segments(doc: dict) -> list[dict]:
    if doc.get("schema") == "cleanfilter-review" or ("segments" in doc and "video" in doc and "analysis" in doc):
        return [s for s in doc.get("segments", []) if s.get("category", "profanity") == "profanity"]
    return list(doc.get("segments", []))


def _duration(doc: dict) -> float | None:
    if isinstance(doc.get("video"), dict) and doc["video"].get("duration"):
        return float(doc["video"]["duration"])
    if doc.get("duration"):
        return float(doc["duration"])
    return None


def _transcription(doc: dict) -> dict:
    """backend/model/device/timings from either file type."""
    out: dict = {}
    if "analysis" in doc:
        a = doc.get("analysis") or {}
        t = a.get("transcription")
        w = (a.get("profanity") or {}).get("whisper") or {}
        src = t or w
        out = {k: src.get(k) for k in ("backend", "model", "device", "vad", "transcribe_s", "model_load_s")}
        out["profanity_elapsed_s"] = (t or {}).get("profanity_elapsed_s") or (a.get("profanity") or {}).get("elapsed_s")
        out["analysis_elapsed_s"] = a.get("elapsed_s")
    else:
        w = doc.get("whisper") or {}
        out = {k: w.get(k) for k in ("backend", "model", "device", "vad", "transcribe_s", "model_load_s")}
        out["profanity_elapsed_s"] = doc.get("elapsed_s")
    if not out.get("backend") and out.get("model"):
        out["backend"] = "faster-whisper"  # files written before backend recording existed
    return out


def _per_min(seconds, duration) -> float | None:
    if seconds is None or not duration:
        return None
    return round(float(seconds) / float(duration) * 60.0, 2)


def _side(doc: dict) -> dict:
    dur = _duration(doc)
    t = _transcription(doc)
    segs = _profanity_segments(doc)
    return {
        "video": (doc.get("video") or {}).get("name") if isinstance(doc.get("video"), dict) else doc.get("video"),
        "duration": dur,
        **t,
        "transcribe_s_per_min": _per_min(t.get("transcribe_s"), dur),
        "profanity_s_per_min": _per_min(t.get("profanity_elapsed_s"), dur),
        "analysis_s_per_min": _per_min(t.get("analysis_elapsed_s"), dur),
        "segments": len(segs),
        "active_segments": sum(1 for s in segs if s.get("action", "mute") != "keep"),
    }


def _match(a: list[dict], b: list[dict], tolerance: float):
    """Greedy matching: same label first (nearest in time), then overlapping segments."""
    pairs = []
    used_a, used_b = set(), set()
    cands = []
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            if _label_key(x) and _label_key(x) == _label_key(y):
                d = abs(float(x["start"]) - float(y["start"]))
                if d <= tolerance:
                    cands.append((d, i, j))
    for d, i, j in sorted(cands):
        if i in used_a or j in used_b:
            continue
        used_a.add(i); used_b.add(j); pairs.append((i, j, "label"))
    cands = []
    for i, x in enumerate(a):
        if i in used_a:
            continue
        for j, y in enumerate(b):
            if j in used_b:
                continue
            ov = min(float(x["end"]), float(y["end"])) - max(float(x["start"]), float(y["start"]))
            if ov > 0:
                cands.append((-ov, i, j))
    for _, i, j in sorted(cands):
        if i in used_a or j in used_b:
            continue
        used_a.add(i); used_b.add(j); pairs.append((i, j, "overlap"))
    only_a = [a[i] for i in range(len(a)) if i not in used_a]
    only_b = [b[j] for j in range(len(b)) if j not in used_b]
    return sorted(pairs), only_a, only_b


def _brief(s: dict) -> dict:
    return {"start": round(float(s["start"]), 3), "end": round(float(s["end"]), 3),
            "label": s.get("label"), "tier": s.get("tier"), "action": s.get("action", "mute"),
            "subtitle_only": bool(s.get("subtitle_only")) or "subtitles only" in str(s.get("reason", ""))}


def compare(doc_a: dict, doc_b: dict, tolerance: float = 3.0) -> dict:
    a = _profanity_segments(doc_a)
    b = _profanity_segments(doc_b)
    pairs, only_a, only_b = _match(a, b, tolerance)
    matched = []
    for i, j, how in pairs:
        x, y = a[i], b[j]
        matched.append({
            "match": how,
            "a": _brief(x), "b": _brief(y),
            "start_delta": round(float(y["start"]) - float(x["start"]), 3),
            "end_delta": round(float(y["end"]) - float(x["end"]), 3),
        })
    deltas = [abs(m["start_delta"]) for m in matched]
    return {
        "type": "cleanfilter-compare",
        "a": _side(doc_a),
        "b": _side(doc_b),
        "matched": matched,
        "only_in_a": [_brief(s) for s in only_a],
        "only_in_b": [_brief(s) for s in only_b],
        "summary": {
            "matched": len(matched),
            "only_in_a": len(only_a),
            "only_in_b": len(only_b),
            "mean_abs_start_delta": round(sum(deltas) / len(deltas), 3) if deltas else None,
            "max_abs_start_delta": round(max(deltas), 3) if deltas else None,
        },
    }


def _fmt_t(s: float) -> str:
    s = float(s)
    h, rem = divmod(int(s), 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}.{int(round((s - int(s)) * 100)):02d}" if h else f"{m}:{sec:02d}.{int(round((s - int(s)) * 100)):02d}"


def _side_line(name: str, s: dict) -> str:
    def f(v, suffix=""):
        return "-" if v is None else f"{v}{suffix}"
    return (f"  {name}: {s.get('video') or '?'}\n"
            f"      backend={f(s.get('backend'))} model={f(s.get('model'))} device={f(s.get('device'))} "
            f"vad={f(s.get('vad'))}\n"
            f"      duration={f(s.get('duration'), 's')}  transcribe={f(s.get('transcribe_s'), 's')} "
            f"({f(s.get('transcribe_s_per_min'), ' s/min')})  profanity step={f(s.get('profanity_elapsed_s'), 's')} "
            f"({f(s.get('profanity_s_per_min'), ' s/min')})"
            + (f"  full analyze={s['analysis_elapsed_s']}s ({f(s.get('analysis_s_per_min'), ' s/min')})"
               if s.get("analysis_elapsed_s") is not None else "")
            + f"\n      profanity segments={s['segments']} (not 'keep': {s['active_segments']})")


def format_report(res: dict, name_a: str = "A", name_b: str = "B") -> str:
    L = [f"A = {name_a}", f"B = {name_b}", "", "Runs:", _side_line("A", res["a"]), _side_line("B", res["b"]), ""]
    sm = res["summary"]
    L.append(f"Matched segments: {sm['matched']}   only in A: {sm['only_in_a']}   only in B: {sm['only_in_b']}"
             + (f"   |start delta| mean {sm['mean_abs_start_delta']}s, max {sm['max_abs_start_delta']}s"
                if sm["matched"] else ""))
    if res["matched"]:
        L.append("")
        L.append(f"  {'A start':>10}  {'B start':>10}  {'d.start':>8}  {'d.end':>8}  {'A label':<24}  B label")
        for m in res["matched"]:
            L.append(f"  {_fmt_t(m['a']['start']):>10}  {_fmt_t(m['b']['start']):>10}  {m['start_delta']:>+8.3f}  "
                     f"{m['end_delta']:>+8.3f}  {str(m['a']['label'] or ''):<24}  {m['b']['label'] or ''}"
                     + ("  (overlap match)" if m["match"] == "overlap" else ""))
    for key, name in (("only_in_a", "Only in A"), ("only_in_b", "Only in B")):
        L.append("")
        L.append(f"{name}: {len(res[key])}")
        for s in res[key]:
            L.append(f"  {_fmt_t(s['start']):>10} - {_fmt_t(s['end']):>10}  {s.get('tier') or '':9} {s.get('label') or ''}"
                     + ("  [subtitles only]" if s["subtitle_only"] else "")
                     + (f"  (action {s['action']})" if s["action"] != "mute" else ""))
    return "\n".join(L)

