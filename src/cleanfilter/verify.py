"""Verification pass: build the clean audio of a review, listen to it, report words still recognisable.

The audio is built with the same filters the renderer uses (mutes on every channel, or centre-aware
on surround tracks; cut ranges silenced so the timeline stays the original one), downmixed to mono,
and transcribed. Every listed word still recognisable is reported with its time and the segment it
belongs to ("leak": a mute that does not cover the word) or none ("miss": the word was never
listed). Words the reviewer chose to keep are not reported.

--fix widens the leaking segments and adds a mute for each miss, then repeats (up to `rounds`).
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import media, review as review_mod
from .segments import merge, read_json, write_json

SCHEMA = "cleanfilter-verify"
NEAR = 1.5          # a word this close to a mute (seconds) belongs to that mute
KEEP_GRACE = 0.5    # a word this close to a kept segment is the reviewer's choice
PAD_BEFORE, PAD_AFTER = 0.08, 0.40  # the padding a fix puts around the word it heard
MAX_WIDEN = 4.0     # a mute that would grow beyond this many seconds gets a separate segment instead


def verify_path_for(review_path: Path) -> Path:
    name = review_path.name
    if name.endswith(".cleanfilter.json"):
        name = name[: -len(".cleanfilter.json")] + ".cleanfilter.verify.json"
    else:
        name = review_path.stem + ".verify.json"
    return review_path.with_name(name)


def _ranges(doc: dict) -> tuple[list[dict], list[dict], list[dict]]:
    """(mutes incl. cut ranges merged, spans forced to every channel, keeps) of a review."""
    segs = doc.get("segments", [])
    silent = [dict(s) for s in segs if s.get("action") in ("mute", "cut", "skip")]
    mutes = merge([{"start": float(s["start"]), "end": float(s["end"]), "action": "mute"} for s in silent], gap=0.0)
    forced = [{"start": float(s["start"]), "end": float(s["end"])} for s in segs
              if s.get("action") == "mute" and s.get("mute_all")]
    keeps = [s for s in segs if s.get("action") == "keep"]
    return mutes, forced, keeps


def clean_audio(video: Path, doc: dict, wav: Path, *, stream: int, mute_mode: str = "all",
                threshold_db: float = -12.0, memo: dict | None = None, log=sys.stderr) -> dict:
    """Write the review's clean audio (stream `stream`, mono 16 kHz) to `wav`. Returns notes."""
    from . import render
    mutes, forced, _keeps = _ranges(doc)
    info = media.probe(video)
    others, notes = render.plan_others(video, info, mutes, mute_mode, forced, threshold_db, False, log, memo,
                                       only=stream)
    auds = [s for s in info["streams"] if s["codec_type"] == "audio"]
    lay = media.layout_of(auds[stream]) if stream < len(auds) else {"centre": None}
    use = lay if (mute_mode == "centre" and lay["centre"] is not None) else None
    if mutes:
        expr = render._mute_expr(mutes)
        oe = render._mute_expr(others[stream]) if others.get(stream) else None
        stmts = render.mute_graph(f"[0:a:{stream}]", "[m]", expr, use, oe, "vg")
        fc = ";".join(stmts + ["[m]aresample=16000,aformat=channel_layouts=mono[o]"])
    else:
        fc = f"[0:a:{stream}]aresample=16000,aformat=channel_layouts=mono[o]"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), *media.filter_complex_args(fc), "-map", "[o]",
                    "-c:a", "pcm_s16le", str(wav)], check=True)
    return {"mute_mode": "centre-aware" if use else "all channels", "centre_plan": notes.get(stream)}


def _transcribe(wav: Path, model: str | None, language: str, device: str, backend: str | None, log):
    from . import profanity
    choice = profanity.choose_backend(backend)
    be = choice["backend"]
    model = model if model and model != "auto" else profanity.default_model(be)
    dur = media.duration(wav)
    if be == "whispercpp":
        from . import whispercpp
        words, meta = whispercpp.transcribe(wav, model, language=language, device=device, duration=dur, log=log)
    else:
        words, meta = profanity.words_from_whisper(wav, model, language=language, device=device, duration=dur, log=log)
    return words, {"backend": be, "model": model, "device": meta.get("device"),
                   "transcribe_s": meta.get("transcribe_s")}


def classify(words, doc: dict, wl) -> list[dict]:
    """Listed words heard in the clean audio, each tied to a segment (leak) or none (miss);
    words inside or next to a segment the reviewer kept are dropped."""
    from .profanity import match_words
    segs = doc.get("segments", [])
    silent = [s for s in segs if s.get("action") in ("mute", "cut", "skip")]
    keeps = [s for s in segs if s.get("action") == "keep"]
    items = []
    for h in match_words(words, wl, 0.0, 0.0):
        ws, we = h.get("word_start", h["start"]), h.get("word_end", h["end"])
        if any(float(k["start"]) - KEEP_GRACE <= we and ws <= float(k["end"]) + KEEP_GRACE for k in keeps):
            continue
        best, gap = None, None
        for s in silent:
            a, b = float(s["start"]), float(s["end"])
            g = max(a - we, ws - b, 0.0)
            if g <= NEAR and (gap is None or g < gap):
                best, gap = s, g
        item = {"start": round(ws, 3), "end": round(we, 3), "word": h.get("label"), "matched": h.get("matched"),
                "tier": h.get("tier"), "kind": "leak" if best else "miss",
                "segment_id": best.get("id") if best else None}
        if best:
            a, b = float(best["start"]), float(best["end"])
            item.update({"segment_start": a, "segment_end": b,
                         "side": "start" if ws < a else "end" if we > b else "inside"})
        items.append(item)
    return items


def _next_id(doc: dict) -> str:
    n = 0
    for s in doc.get("segments", []):
        try:
            n = max(n, int(str(s.get("id", "s0"))[1:]))
        except ValueError:
            pass
    return f"s{n + 1:04d}"


def apply_fix(doc: dict, items: list[dict], centre_mode: bool, round_no: int) -> list[dict]:
    """Widen the segments that leaked and add one for each miss. Returns what was changed."""
    changes = []
    by_id = {s.get("id"): s for s in doc["segments"]}
    seen: list[dict] = []
    for it in items:
        if any(o.get("matched") == it.get("matched") and abs(o["start"] - it["start"]) < 1.0 for o in seen):
            continue  # the same word heard on two audio tracks: one fix
        seen.append(it)
    for it in seen:
        s = by_id.get(it["segment_id"]) if it["kind"] == "leak" else None
        a, b = it["start"] - PAD_BEFORE, it["end"] + PAD_AFTER
        if s is not None and s.get("action") == "mute":
            na, nb = min(float(s["start"]), a), max(float(s["end"]), b)
            if nb - na <= MAX_WIDEN:
                old = (s["start"], s["end"])
                s["start"], s["end"] = round(max(0.0, na), 3), round(nb, 3)
                if centre_mode:
                    s["mute_all"] = True
                s["widened"] = round_no
                changes.append({"change": "widened", "segment_id": s["id"], "from": list(old),
                                "to": [s["start"], s["end"]], "word": it["word"]})
                continue
            s = None
        if s is not None:  # a cut: its edge leaked; mute the word itself
            s = None
        new = {"id": _next_id(doc), "start": round(max(0.0, a), 3), "end": round(b, 3), "action": "mute",
               "suggested_action": "mute", "category": "profanity", "confidence": 0.6,
               "reason": f"listed word \"{it['word']}\" still audible in the verification pass (added automatically)",
               "label": it["word"], "tier": it.get("tier"), "source": "verify", "reviewed": False}
        if centre_mode:
            new["mute_all"] = True
        doc["segments"].append(new)
        by_id[new["id"]] = new
        changes.append({"change": "added", "segment_id": new["id"], "to": [new["start"], new["end"]],
                        "word": it["word"], "kind": it["kind"]})
    doc["segments"].sort(key=lambda s: (float(s["start"]), float(s["end"])))
    return changes


def run(video: str | Path, review_path: str | Path, *, fix: bool = False, rounds: int = 3, mute_mode: str | None = None,
        stream: int | None = None, model: str | None = None, language: str | None = None, device: str = "auto",
        backend: str | None = None, threshold_db: float = -12.0, tiers: list[str] | None = None,
        wordlist: str | None = None, log=sys.stderr) -> dict:
    from . import render
    from .wordlist import WordList
    video, review_path = Path(video), Path(review_path)
    doc = read_json(review_path)
    wl = WordList.load(wordlist, tiers)
    language = language or (doc.get("analysis") or {}).get("language") or "en"
    # every audio track the clean edition would keep is checked (the main track and same-language
    # tracks that line up with it); --audio-stream N checks just that one
    tracks = [stream] if stream is not None else media.plan_audio_tracks(video, language, False, log)["keep"]
    stream = tracks[0]
    mute_mode = (mute_mode or (doc.get("audio") or {}).get("mute_mode") or render.DEFAULT_MUTE_MODE).lower()
    t0 = time.time()
    rounds_out, changes_all, first, memos = [], [], None, {t: {} for t in tracks}
    items: list[dict] = []
    unverified = 0
    for rn in range(1, (rounds if fix else 1) + 1):
        t1 = time.time()
        items, notes_all, tinfo_all = [], {}, {}
        for tr in tracks:
            with tempfile.TemporaryDirectory(prefix="cleanfilter-verify-") as td:
                wav = Path(td) / "clean.wav"
                print(f"[verify] round {rn}: building the clean audio of stream {tr} "
                      f"({mute_mode} muting)", file=log, flush=True)
                notes = clean_audio(video, doc, wav, stream=tr, mute_mode=mute_mode, threshold_db=threshold_db,
                                    memo=memos[tr], log=log)
                words, tinfo = _transcribe(wav, model, language, device, backend, log)
            its = classify(words, doc, wl)
            for it in its:
                it["track"] = tr
            items += its
            notes_all[tr], tinfo_all = notes, tinfo
        items.sort(key=lambda x: (x["start"], x["track"]))
        notes = {"tracks": {str(t): n for t, n in notes_all.items()}, "mute_mode": notes_all[stream]["mute_mode"],
                 "centre_plan": notes_all[stream].get("centre_plan")}
        tinfo = tinfo_all
        leaks = sum(1 for i in items if i["kind"] == "leak")
        rounds_out.append({"round": rn, "recognisable": len(items), "leaks": leaks, "misses": len(items) - leaks,
                           "elapsed_s": round(time.time() - t1, 1), **notes, **tinfo})
        if first is None:
            first = items
        print(f"[verify] round {rn}: {len(items)} listed words still recognisable "
              f"({leaks} in a mute, {len(items) - leaks} with no segment)", file=log, flush=True)
        if not fix or not items:
            break
        ch = apply_fix(doc, items, mute_mode == "centre", rn)
        changes_all += ch
        review_mod.save(review_path, doc)
        print(f"[verify] round {rn}: widened/added {len(ch)} segments", file=log, flush=True)
        if rn == rounds:
            unverified = len(ch)  # the last round's fixes are saved but not listened to again
            break
    result = {"schema": SCHEMA, "version": 1, "video": str(video), "review": str(review_path),
              "created_at": review_mod.now(), "audio_stream": stream, "audio_streams": tracks, "mute_mode": mute_mode, "fix": fix,
              "initial_count": len(first or []), "remaining": len(items), "items": items, "initial_items": first or [],
              "changes": changes_all, "unverified_changes": unverified, "rounds": rounds_out, "elapsed_s": round(time.time() - t0, 1)}
    write_json(verify_path_for(review_path), result)
    return result


def summary_line(res: dict) -> str:
    return (f"{res['initial_count']} listed words recognisable"
            + (f" before the fix, {res['remaining']} in the last of {len(res['rounds'])} check(s)"
               + (f"; {res['unverified_changes']} more fixes were saved after it, not re-checked"
                  if res.get("unverified_changes") else "") if res["fix"] else "")
            + f" ({res['elapsed_s']}s)")
