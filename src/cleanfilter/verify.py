"""Verification pass: build the clean audio of a review, listen to it, report words still recognisable.

The audio is built with the same filters the renderer uses (mutes on every channel, or centre-aware
on surround tracks; cut ranges silenced so the timeline stays the original one), downmixed to mono,
and transcribed. Every listed word still recognisable is reported with its time and the segment it
belongs to ("leak": a mute that does not cover the word) or none ("miss": the word was never
listed). Words the reviewer chose to keep are not reported.

--fix widens the leaking segments and adds a mute for each miss, then repeats (up to `rounds`).
"""
from __future__ import annotations

import copy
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
    from .render import forced_spans
    # a removed scene is silent on every channel
    forced = forced_spans(segs) + [{"start": float(s["start"]), "end": float(s["end"])} for s in segs
                                   if s.get("action") in ("cut", "skip")]
    keeps = [s for s in segs if s.get("action") == "keep"]
    return mutes, forced, keeps


RATE = 16000
WINDOW_PAD = 5.0    # later rounds listen this far around each segment a fix changed
WINDOW_GAP = 1.0    # silence between those windows in the file that is transcribed


class AudioCache:
    """The audio tracks of a film, decoded once (every channel, 16 kHz, 16-bit), or as an earlier step kept
    them (audiocache.py); `folder` takes them when they cannot be kept.

    The check needs each track several times (channel levels around every mute, the muted audio of each
    round). Sample n of a track is film time n / RATE."""

    def __init__(self, video: Path, tracks: list[int], folder: Path, log=sys.stderr):
        from . import audiocache
        self.video, self.tracks = Path(video), list(tracks)
        auds = [s for s in media.probe(video)["streams"] if s["codec_type"] == "audio"]
        self.layouts = {t: (media.layout_of(auds[t]) if t < len(auds) else {"centre": None, "channels": 1})
                        for t in tracks}
        self._open = audiocache.open_tracks(self.video, self.tracks, folder, log)
        self.channels = {t: self._open[t].channels for t in tracks}
        self.data = {t: self._open[t].data for t in tracks}
        self.decode_s = self._open.decode_s

    def close(self) -> None:
        # release the memory maps so the files can be removed (Windows keeps a mapped file locked)
        self.data.clear()
        self._open.close()

    def reader(self, track: int):
        """(start, duration) -> float32 (frames, channels): the window centre.plan asks for."""
        from .audiocache import window
        return lambda start, dur: window(self.data[track], start, dur)


def clean_mono(cache: AudioCache, doc: dict, track: int, mute_mode: str = "all", threshold_db: float = -12.0,
               memo: dict | None = None, log=sys.stderr):
    """The review's clean audio of one track as mono 16 kHz int16 samples, built the way the renderer mutes:
    every channel silenced, or on a surround track the dialogue channel only, plus the other channels where
    the plan says so. Returns (samples, notes)."""
    import numpy as np
    from . import centre as centre_mod, muteplan, render
    mutes, forced, _keeps = _ranges(doc)
    mm, lay, nch = cache.data[track], cache.layouts[track], cache.channels[track]
    info = media.probe(cache.video)
    others, notes = render.plan_others(cache.video, info, mutes, mute_mode, forced, threshold_db, False, log, memo,
                                       only=track, readers={track: cache.reader(track)},
                                       auto=muteplan.auto_spans(doc["segments"]),
                                       auto_stream=(doc.get("mute_plan") or {}).get("stream"))
    use = mute_mode == "centre" and lay.get("centre") is not None and bool(lay.get("ffmpeg_layout"))
    if nch > 2 and lay.get("ffmpeg_layout"):
        w = np.array(centre_mod.downmix_weights(lay["ffmpeg_layout"], nch), np.float32) / 2.0
    else:
        w = np.full(nch, 1.0 / nch, np.float32)
    n = mm.shape[0]
    out = np.empty(n, np.int16)
    step = RATE * 120
    for i in range(0, n, step):
        x = np.asarray(mm[i:i + step], np.float32)
        out[i:i + step] = np.clip(x @ w, -32768, 32767).astype(np.int16)
    idx = lambda s: min(n, max(0, int(round(float(s) * RATE))))  # noqa: E731
    if use:
        wb = w.copy()
        wb[lay["centre"]] = 0.0
        duck = render.duck_db()
        if duck > 0:
            wb *= 10 ** (-duck / 20)
        for m in mutes:      # the dialogue channel goes; the rest plays on
            i, j = idx(m["start"]), idx(m["end"])
            if j > i:
                out[i:j] = np.clip(np.asarray(mm[i:j], np.float32) @ wb, -32768, 32767).astype(np.int16)
        for o in others.get(track) or []:
            out[idx(o["start"]):idx(o["end"])] = 0
    else:
        for m in mutes:
            out[idx(m["start"]):idx(m["end"])] = 0
    return out, {"mute_mode": "centre-aware" if use else "all channels", "centre_plan": notes.get(track)}


def _write_wav(path: Path, samples) -> None:
    import wave
    with wave.open(str(path), "wb") as wv:
        wv.setnchannels(1)
        wv.setsampwidth(2)
        wv.setframerate(RATE)
        wv.writeframes(samples.tobytes())


def _windows_around(changes: list[dict], total_s: float) -> list[tuple[float, float]]:
    """Merged windows of WINDOW_PAD around the segments a fix changed."""
    spans = sorted((max(0.0, float(c["to"][0]) - WINDOW_PAD), min(total_s, float(c["to"][1]) + WINDOW_PAD))
                   for c in changes)
    out: list[list[float]] = []
    for a, b in spans:
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        elif b > a:
            out.append([a, b])
    return [(a, b) for a, b in out]


def _listen(samples, folder: Path, windows, model, language, device, backend, log):
    """Transcribe the clean audio: all of it, or only `windows` (film-time spans) joined into one short file,
    with the word times mapped back to film time."""
    import dataclasses
    import numpy as np
    wav = folder / "clean.wav"
    if windows is None:
        _write_wav(wav, samples)
        return _transcribe(wav, model, language, device, backend, log)
    gap = np.zeros(int(WINDOW_GAP * RATE), np.int16)
    parts, table, pos = [], [], 0.0
    for a, b in windows:
        x = samples[int(a * RATE):int(b * RATE)]
        table.append((pos, pos + len(x) / RATE, a))
        parts += [x, gap]
        pos += len(x) / RATE + WINDOW_GAP
    _write_wav(wav, np.concatenate(parts) if parts else gap)
    words, tinfo = _transcribe(wav, model, language, device, backend, log)
    out = []
    for wd in words:
        for p0, p1, a in table:
            if p0 <= wd.start < p1:
                shift = a - p0
                out.append(dataclasses.replace(wd, start=wd.start + shift, end=min(wd.end, p1) + shift))
                break
    return out, tinfo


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


class _Samples:
    """The clean audio as closepass.whisper_windows wants it; `quiet` spans are silenced on top."""
    has_centre = False

    def __init__(self, samples, quiet=()):
        self.x, self.quiet, self.duration = samples, list(quiet), len(samples) / RATE

    def window(self, a: float, b: float, channel: str = "mix"):
        import numpy as np
        i0 = max(0, int(round(a * RATE)))
        out = np.asarray(self.x[i0:int(round(b * RATE))], np.float32) / 32768.0
        for u, v in self.quiet:
            i, j = int(round(u * RATE)) - i0, int(round(v * RATE)) - i0
            if j > 0 and i < len(out):
                out[max(0, i):j] = 0
        return out


def _in_silence(samples, it: dict) -> bool:
    """Does nothing sound where this word was heard? Then no mute can be missing there."""
    from .centre import peak_db
    return peak_db(_Samples(samples).window(float(it["start"]), float(it["end"])), RATE // 10) < CLOSE_SILENT_DB


def _same_word(a: dict, b: dict) -> bool:
    """One spoken word reported twice: on two tracks (up to a second apart), or on one track at the same time."""
    if a.get("matched") != b.get("matched"):
        return False
    if a.get("track") != b.get("track") or a.get("cause") or b.get("cause"):
        return abs(a["start"] - b["start"]) < 1.0
    return a["start"] < b["end"] and b["start"] < a["end"]


def place_silent(items: list[dict], samples, again) -> tuple[list[dict], list[dict]]:
    """Sort out the words heard where the clean audio is silent. Whisper's word times drift by seconds in a
    whole film, and it guesses words from the sentence around them; muting that spot again changes nothing.
    So those places are listened to once more in short windows (`again(windows)` -> items; None: this was
    one already). Returns (words that really sound, words that were only guessed)."""
    ghosts = [it for it in items if _in_silence(samples, it)]
    real = [it for it in items if it not in ghosts]
    if not ghosts:
        return real, []
    if again is not None:
        spans = [{"to": [it["start"], it["end"]]} for it in ghosts]
        for it in again(_windows_around(spans, len(samples) / RATE)):
            if not _in_silence(samples, it) and not any(_same_word(it, o) for o in real):
                real.append(it)
    return real, [g for g in ghosts if not any(o.get("matched") == g.get("matched")
                                               and abs(o["start"] - g["start"]) <= WINDOW_PAD for o in real)]


CLOSE_MARGINS = (0.6, 1.5)   # s of sound around a mute in its two close windows
CLOSE_SILENT_DB = -65.0      # loudest 0.1 s inside a mute below this (dBFS): nothing is left there to hear
CLOSE_EDGE = 0.25            # s: how much wider than the mute the second control silences


def close_listen(samples, doc: dict, wl, only: set | None = None, *, language: str = "en", device: str = "auto",
                 backend: str | None = None, model: str | None = None, log=sys.stderr) -> list[dict]:
    """Listen to every word mute on its own, in two short windows of the clean audio.

    A word left in the other speakers or cut off at its edge is lost in a whole-film transcription, but a
    viewer hears it, and so does Whisper up close. Up close Whisper also guesses ("What the ... are those?"),
    so each hit is played to it twice more: with the mute made fully silent (word gone: it was in the other
    channels, cause "channels") and with a little more silenced on both sides (gone: "edge"). A word it
    still reports then is a guess, and dropped. only: segment ids to listen to. Needs a graphics card."""
    from . import closepass, profanity
    from .profanity import match_words
    choice = profanity.choose_backend(backend)
    if device == "cpu" or choice.get("device") != "cuda":
        print("[verify] no graphics card for the transcription: the close check of each mute is skipped",
              file=log, flush=True)
        return []
    from .subclean import segment_kind
    model = model if model and model != "auto" else profanity.default_model(choice["backend"])
    segs = doc.get("segments", [])
    keeps = [s for s in segs if s.get("action") == "keep" and segment_kind(s) == "word"]
    todo = [s for s in segs if s.get("action") == "mute" and segment_kind(s) == "word"
            and (only is None or s.get("id") in only)
            and not any(float(k["start"]) < float(s["end"]) + 2.0 and float(k["end"]) > float(s["start"]) - 2.0
                        for k in keeps)]
    if not todo:
        return []
    print(f"[verify] listening closely to {len(todo)} mutes", file=log, flush=True)
    silent = [(float(s["start"]), float(s["end"])) for s in segs if s.get("action") in ("mute", "cut", "skip")]

    def heard(which: list[dict], quiet) -> dict[str, dict]:
        wins = [(max(0.0, float(s["start"]) - m), min(len(samples) / RATE, float(s["end"]) + m), "mix")
                for s in which for m in CLOSE_MARGINS]
        res = closepass.whisper_windows(_Samples(samples, quiet), wins, backend=choice["backend"], model=model,
                                        language=language, device=device, log=log)
        out = {}
        for k, words in enumerate(res):
            hit = match_words(words, wl, 0.0, 0.0)
            if hit:
                out.setdefault(which[k // len(CLOSE_MARGINS)]["id"], hit[0])
        return out

    first = heard(todo, ())
    hits = [s for s in todo if s["id"] in first]
    if not hits:
        return []
    still = heard(hits, silent)
    rest = [s for s in hits if s["id"] in still]
    guess = heard(rest, [(a - CLOSE_EDGE, b + CLOSE_EDGE) for a, b in silent]) if rest else {}
    # Whisper's guesses also change from one listen to the next: a mute that is silent already cannot leak
    from .centre import peak_db
    clean = _Samples(samples)
    for s in hits:
        if s["id"] not in still and peak_db(clean.window(float(s["start"]), float(s["end"])), RATE // 10) < CLOSE_SILENT_DB:
            guess[s["id"]] = first[s["id"]]
    items = []
    for s in hits:
        if s["id"] in guess:
            continue
        a, b, h = float(s["start"]), float(s["end"]), first[s["id"]]
        items.append({"start": a, "end": b, "word": h.get("label"), "matched": h.get("matched"), "tier": h.get("tier"),
                      "kind": "leak", "segment_id": s["id"], "segment_start": a, "segment_end": b, "side": "inside",
                      "cause": "edge" if s["id"] in still else "channels"})
    print(f"[verify] close check: {len(hits)} mutes with a listed word, {len(guess)} of them only guessed, "
          f"{len(items)} really heard", file=log, flush=True)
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
        if any(_same_word(o, it) or (it.get("cause") and o.get("segment_id") == it["segment_id"]) for o in seen):
            continue  # the same word heard on two audio tracks, or in both checks: one fix
        seen.append(it)
    for it in seen:
        s = by_id.get(it["segment_id"]) if it["kind"] == "leak" else None
        a, b = it["start"] - PAD_BEFORE, it["end"] + PAD_AFTER
        if it.get("cause") == "channels" and s is not None and centre_mode and s.get("mute_all") is not True:
            s["mute_all"], s["widened"] = True, round_no     # the mute is in the right place, but only on one channel
            at = [s["start"], s["end"]]
            changes.append({"change": "every channel", "segment_id": s["id"], "from": at, "to": at, "word": it["word"]})
            continue
        if it.get("cause"):
            a, b = it["start"] - CLOSE_EDGE, it["end"] + CLOSE_EDGE
        if s is not None and s.get("action") == "mute":
            na, nb = min(float(s["start"]), a), max(float(s["end"]), b)
            if nb - na <= MAX_WIDEN:
                old = (s["start"], s["end"])
                if (na, nb) == (float(old[0]), float(old[1])) and (not centre_mode or s.get("mute_all") is True):
                    continue    # everything there is silent already: not a change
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


def _replay(segs: list[dict], changes: list[dict], fixed: dict[str, dict]) -> bool:
    """Make a repair's changes in another copy of the segments (`fixed`: the repaired segments by id). A
    segment that is gone, no longer a mute, or moved elsewhere there is left as it is. An added segment whose
    id was given to something else meanwhile gets a new one (also in `changes`)."""
    by_id = {s.get("id"): s for s in segs}
    did = False
    for c in changes:
        src, s = fixed.get(c["segment_id"]), by_id.get(c["segment_id"])
        if src is None:
            continue
        if c["change"] == "added":
            if s is not None and s.get("source") == "verify" and s.get("label") == src.get("label"):
                continue
            new = dict(src)
            if s is not None:
                new["id"] = c["segment_id"] = _next_id({"segments": [*segs, *fixed.values()]})
            segs.append(new)
            by_id[new["id"]] = new
            did = True
            continue
        if s is None or s.get("action") != "mute" or float(s["start"]) >= float(c["to"][1]) \
                or float(s["end"]) <= float(c["to"][0]):
            continue
        want = {"start": min(float(s["start"]), float(c["to"][0])), "end": max(float(s["end"]), float(c["to"][1])),
                **{k: src[k] for k in ("mute_all", "widened") if k in src}}
        if any(s.get(k) != v for k, v in want.items()):
            s.update(want)
            did = True
    segs.sort(key=lambda s: (float(s["start"]), float(s["end"])))
    return did


KEEP_REPAIRS = 10   # repairs remembered in a review


def save_fixes(review_path: Path, doc: dict, changes: list[dict]) -> None:
    """Write one round's changes into the review file as it is now: the reviewer may have saved edits while the
    repair was listening. `doc` continues with the result. The review remembers what each repair changed
    ("repairs"), so a page that was opened before it can be told apart (keep_repairs)."""
    now = read_json(review_path)
    _replay(now["segments"], changes, {s.get("id"): s for s in doc["segments"]})
    past = now.get("repairs") or []
    past.append({"n": max([int(r.get("n", 0)) for r in past], default=0) + 1, "at": review_mod.now(),
                 "changes": [{k: c[k] for k in ("change", "segment_id", "to") if k in c} for c in changes]})
    now["repairs"] = past[-KEEP_REPAIRS:]
    review_mod.save(review_path, now)
    doc.clear()
    doc.update(now)


def keep_repairs(stored: dict, new_segs: list[dict], seen: int | None) -> bool:
    """The review page sends its whole list of segments. When it was opened before a repair (`seen`: the last
    repair it knows of), saving it would silently undo the repair: make those changes in its list too."""
    fixed = {s.get("id"): s for s in stored.get("segments") or []}
    did = False
    for r in stored.get("repairs") or []:
        if int(r.get("n", 0)) > (seen or 0):
            did = _replay(new_segs, copy.deepcopy(r["changes"]), fixed) or did
    return did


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
    guessed: list[dict] = []
    items: list[dict] = []
    unverified = 0
    last_changes: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="cleanfilter-verify-") as td:
        cache = AudioCache(video, tracks, Path(td), log)
        try:
            def decide():
                # what the review has no answer for yet is decided here and written there
                from . import muteplan
                new = muteplan.ensure(video, doc, transcribe=True, stream=stream, log=log,
                                      reader=cache.reader(stream), threshold_db=threshold_db)
                muteplan.record(review_path, doc, new)
            if mute_mode == "centre":
                decide()
            for rn in range(1, (rounds if fix else 1) + 1):
                t1 = time.time()
                found, notes_all, tinfo_all, silent_hits, close_error = [], {}, {}, [], None
                for tr in tracks:
                    print(f"[verify] round {rn}: building the clean audio of stream {tr} "
                          f"({mute_mode} muting)", file=log, flush=True)
                    samples, notes = clean_mono(cache, doc, tr, mute_mode, threshold_db, memos[tr], log)
                    # round 1 listens to the whole film; later rounds only around what the last fix changed
                    windows = None if rn == 1 else _windows_around(last_changes, len(samples) / RATE)
                    if windows is not None:
                        print(f"[verify] round {rn}: listening to {len(windows)} window(s) around the "
                              f"{len(last_changes)} segments the last fix changed", file=log, flush=True)
                    words, tinfo = _listen(samples, Path(td), windows, model, language, device, backend, log)
                    def again(wins, samples=samples):
                        print(f"[verify] listening again to {len(wins)} window(s) where a word was heard in silence",
                              file=log, flush=True)
                        return classify(_listen(samples, Path(td), wins, model, language, device, backend, log)[0], doc, wl)
                    its, ghosts = place_silent(classify(words, doc, wl), samples, again if rn == 1 else None)
                    silent_hits += [dict(g, track=tr) for g in ghosts]
                    try:
                        its += close_listen(samples, doc, wl, None if rn == 1 else {c["segment_id"] for c in last_changes},
                                            language=language, device=device, backend=backend, model=model, log=log)
                    except Exception as e:  # noqa: BLE001  the whole-film check still counts
                        print(f"[verify] the close check could not run: {e}", file=log, flush=True)
                        close_error = str(e)[:300]
                    del samples
                    for it in its:
                        it["track"] = tr
                    found += its
                    notes_all[tr], tinfo_all = notes, tinfo
                items = sorted(found, key=lambda x: (x["start"], x["track"]))
                notes = {"tracks": {str(t): n for t, n in notes_all.items()},
                         "mute_mode": notes_all[stream]["mute_mode"],
                         "centre_plan": notes_all[stream].get("centre_plan")}
                tinfo = tinfo_all
                leaks = sum(1 for i in items if i["kind"] == "leak")
                rounds_out.append({"round": rn, "recognisable": len(items), "leaks": leaks,
                                   "misses": len(items) - leaks, "elapsed_s": round(time.time() - t1, 1),
                                   "scope": "whole film" if rn == 1 else "around the last fix", "guessed": len(silent_hits),
                                   **({"close_check_error": close_error} if close_error else {}), **notes, **tinfo})
                guessed += silent_hits
                if first is None:
                    first = items
                print(f"[verify] round {rn}: {len(items)} listed words still recognisable "
                      f"({leaks} in a mute, {len(items) - leaks} with no segment)", file=log, flush=True)
                if not fix or not items:
                    break
                ch = apply_fix(doc, items, mute_mode == "centre", rn)
                if not ch:
                    break
                save_fixes(review_path, doc, ch)
                changes_all += ch
                last_changes = ch
                print(f"[verify] round {rn}: widened/added {len(ch)} segments", file=log, flush=True)
                if rn == rounds:
                    unverified = len(ch)  # the last round's fixes are saved but not listened to again
                    break
            if changes_all and mute_mode == "centre":
                decide()    # for the mutes that moved or are new, or the next check would still have to
        finally:
            decode_s = cache.decode_s
            cache.close()
    result = {"schema": SCHEMA, "version": 1, "video": str(video), "review": str(review_path),
              "created_at": review_mod.now(), "audio_stream": stream, "audio_streams": tracks, "mute_mode": mute_mode, "fix": fix,
              "initial_count": len(first or []), "remaining": len(items), "items": items, "initial_items": first or [],
              "guessed": guessed,
              "changes": changes_all, "unverified_changes": unverified, "rounds": rounds_out, "decode_s": decode_s, "elapsed_s": round(time.time() - t0, 1)}
    write_json(verify_path_for(review_path), result)
    return result


def summary_line(res: dict) -> str:
    n = len(res.get("guessed") or [])
    failed = next((r["close_check_error"] for r in res["rounds"] if r.get("close_check_error")), None)
    return (f"{res['initial_count']} listed words recognisable"
            + (f" before the fix, {res['remaining']} in the last of {len(res['rounds'])} check(s)"
               + (f"; {res['unverified_changes']} more fixes were saved after it, not re-checked"
                  if res.get("unverified_changes") else "") if res["fix"] else "")
            + (f"; {n} more were only guessed, the clean sound is silent there" if n else "")
            + (f"; the close check of each mute could not run ({failed[:120]})" if failed else "")
            + f" ({res['elapsed_s']}s)")
