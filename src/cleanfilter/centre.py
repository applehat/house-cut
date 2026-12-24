"""Centre-aware muting: decide, per mute, whether the channels other than the centre must be silenced.

Dialogue sits in the front-centre channel of a surround track; music and effects mostly do not. Muting
only the centre keeps the film's sound bed (no "hole" in the music at every bleep), but the word can
also be present in the other channels: front left/right often carry a little speech, and some
mixes pan a voice into them. So the other channels are silenced too over a mute when either

  * the word is shouted (the centre channel peaks above `loud_db`): its echo carries, or
  * a transcription of those channels alone (front, surrounds, effects) hears a listed word there.

Only the second test needs a speech model; without one, the first decides alone.

Loud music or effects under a word (the other channels above -12 dB relative to the centre) used to silence
everything too. In a measured 5.1 film that rule fired on 63 of 261 mutes and the word was never heard in the
other channels of any of them, so it is now only a tag ("music") the reviewer can filter on.
Stereo / mono tracks and layouts without a centre channel are never planned (they are muted fully).
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

from . import media

RATE = 16000
THRESHOLD_DB = -12.0
CONTEXT = 1.0  # seconds of audio kept around a mute for the channel-group transcription
GAP = 1.0      # seconds of silence between windows in the transcription file
READERS = 6    # windows read from the file side by side
SILENT_DB = -70.0  # a window quieter than this in every channel needs nothing
LOUD_DB = -21.0    # a word whose loudest 0.3 s on the centre channel reaches this is shouted: mute every channel


def loud_db() -> float:
    """Shouted words echo in the other channels and stay audible there even when turned down, so a mute
    whose centre channel peaks at or above this level (dBFS, loudest 0.3 s) silences every channel.
    Measured on one film: the median word peaks at -26, the loudest quarter above -21.
    CLEANFILTER_LOUD_DB overrides; a value of 0 or more switches the rule off."""
    import os
    try:
        return float(os.environ.get("CLEANFILTER_LOUD_DB", LOUD_DB))
    except ValueError:
        return LOUD_DB


def peak_db(x: np.ndarray, frame: int = int(RATE * 0.3)) -> float:
    """Level of the loudest `frame` samples of a mono signal (dBFS)."""
    if x.size == 0:
        return -120.0
    if x.size < frame:
        return level_db(x)
    k = x.size // frame
    fr = x[:k * frame].reshape(k, frame).astype(np.float64)
    return float(10 * np.log10(np.max(np.mean(fr ** 2, axis=1)) + 1e-12))


def read_window(video: Path, stream: int, start: float, dur: float, channels: int) -> np.ndarray:
    """float32 (frames, channels) of one window of an audio stream, resampled to 16 kHz."""
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{max(0.0, start):.3f}", "-t", f"{dur:.3f}", "-i", str(video),
           "-map", f"0:a:{stream}", "-vn", "-ar", str(RATE), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    n = len(raw) // (4 * channels)
    return np.frombuffer(raw[: n * 4 * channels], np.float32).reshape(-1, channels)


def level_db(x: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(np.square(x))) + 1e-9)) if x.size else -120.0


def downmix_weights(layout: str | None, n: int) -> list[float]:
    """Stereo downmix gain of each channel (ITU style: centre at -3 dB, surrounds at -6 dB, no LFE)."""
    names = media.CHANNELS.get(layout or "", "").split() or [""] * n
    w = {"FL": 1.0, "FR": 1.0, "FC": 0.7071, "LFE": 0.0}
    return [w.get(x, 0.5) for x in names]


def window_levels(win: np.ndarray, centre: int, lfe: int | None, weights: list[float] | None = None) -> dict:
    """Level of the centre channel, of the other full-range channels together, and their ratio (dB).
    With `weights` also the estimated level of the stereo downmix (`mix_db`) and of the downmix without
    the centre channel (`bed_db`: what is left when only the centre is silenced)."""
    cols = [k for k in range(win.shape[1]) if k != centre and k != lfe]
    c = level_db(win[:, centre])
    o = level_db(win[:, cols]) if cols else -120.0
    out = {"centre_db": round(c, 1), "others_db": round(o, 1), "ratio_db": round(o - c, 1)}
    if weights:
        p = np.mean(np.square(win), axis=0)  # power per channel (channels treated as uncorrelated)
        mix = float(np.sum([weights[k] ** 2 * p[k] for k in range(win.shape[1])]))
        bed = mix - weights[centre] ** 2 * float(p[centre])
        db = lambda x: round(float(10 * np.log10(max(x, 1e-12))), 1)  # noqa: E731
        out.update({"mix_db": db(mix), "bed_db": db(bed)})
    return out


NORMALISE_DB = -20.0   # level the channel-group windows are brought to before transcribing
MAX_GAIN_DB = 40.0


def others_mono(win: np.ndarray, centre: int, lfe: int | None, weights: list[float] | None = None) -> np.ndarray:
    """Mono mix of the channels other than the centre (stereo-downmix weights), brought to a fixed level:
    a word that leaks into the front or surround channels is faint next to the centre, but a speech model
    hears it once it is as loud as normal speech."""
    cols = [k for k in range(win.shape[1]) if k != centre and k != lfe]
    if not cols:
        return np.zeros(len(win), np.float32)
    w = np.array([(weights[k] if weights else 1.0) for k in cols], np.float32)
    x = (win[:, cols] * w).sum(axis=1)
    lvl = level_db(x)
    if lvl < -75:
        return np.zeros(len(win), np.float32)
    gain = 10 ** (min(NORMALISE_DB - lvl, MAX_GAIN_DB) / 20)
    return np.clip(x * gain, -1, 1).astype(np.float32)


def _write_wav(path: Path, x: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


def _lfe_index(layout: str | None) -> int | None:
    names = media.CHANNELS.get(layout or "", "").split()
    return names.index("LFE") if "LFE" in names else None


def _covered(a: float, b: float, spans: list[dict], eps: float = 1e-3) -> bool:
    """Is a-b completely inside the union of the spans?"""
    pos = a
    for f in sorted(spans, key=lambda x: x["start"]):
        if f["start"] > pos + eps:
            break
        pos = max(pos, f["end"])
        if pos >= b - eps:
            return True
    return False


def _read_all(rd, spans: list[tuple[float, float]], workers: int) -> list[np.ndarray]:
    """Read several (start, duration) windows; each is its own ffmpeg call, so a few run side by side."""
    if workers < 2 or len(spans) < 2:
        return [rd(*s) for s in spans]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda s: rd(*s), spans))


def plan(video: Path, stream: int, mutes: list[dict], *, reader=None, **kw) -> dict:
    """See _plan. Without a `reader` the decoded audio an earlier step kept is used when there is some."""
    kept = None
    if reader is None and mutes:
        from . import audiocache
        kept = audiocache.open_kept(video, [stream])
        if kept is not None:
            reader = lambda start, dur: audiocache.window(kept[stream].data, start, dur)  # noqa: E731
    try:
        return _plan(video, stream, mutes, reader=reader, **kw)
    finally:
        if kept is not None:
            kept.close()


def _plan(video: Path, stream: int, mutes: list[dict], *, lay: dict | None = None, threshold_db: float = THRESHOLD_DB,
         transcribe: bool = True, model: str | None = None, forced: list[dict] | None = None,
         log=sys.stderr, memo: dict | None = None, reader=None) -> dict:
    """Which mutes need the non-centre channels silenced too.

    Returns {"others": [ {"start","end","why"}...], "segments": n, "loud": n, "heard": n, "music": n,
    "forced": n, "transcribed": bool, "ratio_db": {median, p90, max}, "windows": [...]}. `forced` are spans
    already decided (by the reviewer, the mute check or the stored plan): every channel, or with
    "centre_only" the dialogue channel only; a mute they cover is not looked at again.
    Each window says its "kind" ("shouted", "heard" or None) and whether "music" is loud under it
    (the other channels above `threshold_db` relative to the centre), which decides nothing.
    `reader(start, duration)` returns a window of already decoded audio; without it each window is read
    from the file with its own ffmpeg call."""
    lay = lay or media.audio_layout(video, stream)
    if lay.get("centre") is None:
        return {"others": [], "skipped": "no centre channel"}
    centre, lfe, nch = lay["centre"], _lfe_index(lay.get("ffmpeg_layout")), lay["channels"]
    wts = downmix_weights(lay.get("ffmpeg_layout"), nch)
    marked: list[dict] = []
    windows: list[tuple[dict, np.ndarray, dict]] = []
    memo = memo if memo is not None else {}   # (start, end) -> why it needs the other channels, or None
    loud = loud_db()
    rd = reader or (lambda start, dur: read_window(video, stream, start, dur, nch))
    # a segment the reviewer set to "dialogue channel only" (mute_all false) is never widened to every channel
    never = [f for f in (forced or []) if f.get("centre_only")]
    forced = [f for f in (forced or []) if not f.get("centre_only")]
    todo = [m for m in mutes if (round(float(m["start"]), 3), round(float(m["end"]), 3)) not in memo
            and not _covered(float(m["start"]), float(m["end"]), never + forced)]
    wins = _read_all(rd, [(float(m["start"]), float(m["end"]) - float(m["start"])) for m in todo],
                     0 if reader else READERS)
    for m, win in zip(todo, wins):
        a, b = float(m["start"]), float(m["end"])
        if win.shape[0] < 16:
            continue
        lv = window_levels(win, centre, lfe, wts)
        lv.update(kind=None, music=False)
        windows.append((m, win, lv))
        if lv["others_db"] < SILENT_DB and lv["centre_db"] < SILENT_DB:
            continue
        pk = peak_db(win[:, centre])
        lv["centre_peak_db"] = round(pk, 1)
        lv["music"] = lv["ratio_db"] > threshold_db
        if loud < 0 and pk >= loud:
            lv["kind"] = "shouted"
            why = f"loud word (centre peaks at {pk:.0f} dB)"
            marked.append({"start": a, "end": b, "why": why})
            memo[(round(a, 3), round(b, 3))] = why

    n_heard = 0
    did_transcribe = False
    rest = [(m, lv) for m, _w, lv in windows
            if lv["kind"] is None]
    if transcribe and rest:
        try:
            heard = _heard_in_others(video, stream, [m for m, _ in rest], centre, lfe, nch, model, log, wts, rd,
                                     0 if reader else READERS)
            did_transcribe = True
        except Exception as e:  # no whisper, no GPU, anything: loudness alone then decides
            print(f"[centre] channel-group transcription skipped ({e}); only shouted words silence every channel",
                  file=log, flush=True)
            heard = set()
        for m, lv in rest:
            key = (round(float(m["start"]), 3), round(float(m["end"]), 3))
            if id(m) in heard:
                n_heard += 1
                lv["kind"] = "heard"
                why = "a listed word is heard in the other channels"
                marked.append({"start": float(m["start"]), "end": float(m["end"]), "why": why})
                memo[key] = why
            elif did_transcribe:
                memo[key] = None
    n_loud = sum(1 for x in marked if x["why"].startswith("loud"))
    for k, why in memo.items():    # decisions made in an earlier round
        if why and not any(abs(x["start"] - k[0]) < 1e-6 and abs(x["end"] - k[1]) < 1e-6 for x in marked):
            marked.append({"start": k[0], "end": k[1], "why": why})
    n_forced = 0
    for f in forced or []:
        if not any(x["start"] <= f["start"] and f["end"] <= x["end"] for x in marked):
            marked.append({"start": float(f["start"]), "end": float(f["end"]), "why": f.get("why") or "set to mute everything"})
            n_forced += 1
    marked.sort(key=lambda x: x["start"])
    ratios = [lv["ratio_db"] for _m, _w, lv in windows if lv["centre_db"] > SILENT_DB]
    stats = ({"median": round(float(np.median(ratios)), 1), "p90": round(float(np.percentile(ratios, 90)), 1),
              "max": round(float(max(ratios)), 1)} if ratios else {})
    return {"others": marked, "segments": len(mutes), "loud": n_loud, "heard": n_heard, "forced": n_forced,
            "music": sum(1 for _m, _w, lv in windows if lv["music"]),
            "transcribed": did_transcribe, "threshold_db": threshold_db, "ratio_db": stats,
            "windows": [dict(start=float(m["start"]), end=float(m["end"]), **lv,
                             others=any(abs(x["start"] - float(m["start"])) < 1e-6 for x in marked))
                        for m, _w, lv in windows]}


def _heard_in_others(video, stream, mutes, centre, lfe, nch, model, log, weights=None, rd=None,
                     workers: int = 0) -> set[int]:
    """ids of the mutes in whose window a listed word is heard in the non-centre channels."""
    from . import whispercpp
    from .profanity import match_words
    from .wordlist import WordList
    wl = WordList.load()
    parts, offsets, pos = [], [], 0.0
    sil = np.zeros(int(GAP * RATE), np.float32)
    rd = rd or (lambda start, dur: read_window(video, stream, start, dur, nch))
    starts = [max(0.0, float(m["start"]) - CONTEXT) for m in mutes]
    wins = _read_all(rd, [(t0, float(m["end"]) + CONTEXT - t0) for m, t0 in zip(mutes, starts)], workers)
    for m, t0, win in zip(mutes, starts, wins):
        x = others_mono(win, centre, lfe, weights)
        offsets.append((pos, pos + len(x) / RATE, t0, m))
        parts += [x, sil]
        pos += len(x) / RATE + GAP
    if not parts:
        return set()
    with tempfile.TemporaryDirectory(prefix="cleanfilter-centre-") as td:
        wav = Path(td) / "others.wav"
        _write_wav(wav, np.concatenate(parts))
        words, _meta = whispercpp.transcribe(wav, model or whispercpp.DEFAULT_MODEL, language="en", vad=True,
                                             duration=pos, log=log)
    out: set[int] = set()
    for h in match_words(words, wl, 0.0, 0.0):
        for a, b, t0, m in offsets:
            if h["end"] > a and h["start"] < b:
                s, e = t0 + (h["start"] - a), t0 + (h["end"] - a)
                if s < float(m["end"]) + 0.3 and e > float(m["start"]) - 0.3:
                    out.add(id(m))
    return out
