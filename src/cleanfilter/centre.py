"""Centre-aware muting: decide, per mute, whether the channels other than the centre must be silenced.

Dialogue sits in the front-centre channel of a surround track; music and effects mostly do not. Muting
only the centre keeps the film's sound bed (no "hole" in the music at every bleep), but the word can
also be present in the other channels: front left/right often carry a little speech, and some
mixes pan a voice into them. So the other channels are silenced too over a mute when either

  * their level over the mute, relative to the centre channel, is above a threshold (default -12 dB;
    in a measured 7.1 mix the median was -19 dB, the 90th percentile -8 dB), or
  * a transcription of those channels alone (front, surrounds, effects) hears a listed word there.

Only the second test needs a speech model; without one, the level test decides alone.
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
SILENT_DB = -70.0  # a window quieter than this in every channel needs nothing


def read_window(video: Path, stream: int, start: float, dur: float, channels: int) -> np.ndarray:
    """float32 (frames, channels) of one window of an audio stream, resampled to 16 kHz."""
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{max(0.0, start):.3f}", "-t", f"{dur:.3f}", "-i", str(video),
           "-map", f"0:a:{stream}", "-vn", "-ar", str(RATE), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    n = len(raw) // (4 * channels)
    return np.frombuffer(raw[: n * 4 * channels], np.float32).reshape(-1, channels)


def level_db(x: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(np.square(x))) + 1e-9)) if x.size else -120.0


def window_levels(win: np.ndarray, centre: int, lfe: int | None) -> dict:
    """Level of the centre channel, of the other full-range channels together, and their ratio (dB)."""
    cols = [k for k in range(win.shape[1]) if k != centre and k != lfe]
    c = level_db(win[:, centre])
    o = level_db(win[:, cols]) if cols else -120.0
    return {"centre_db": round(c, 1), "others_db": round(o, 1), "ratio_db": round(o - c, 1)}


def others_mono(win: np.ndarray, centre: int, lfe: int | None) -> np.ndarray:
    cols = [k for k in range(win.shape[1]) if k != centre and k != lfe]
    return win[:, cols].mean(axis=1) if cols else np.zeros(len(win), np.float32)


def _write_wav(path: Path, x: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


def _lfe_index(layout: str | None) -> int | None:
    names = media.CHANNELS.get(layout or "", "").split()
    return names.index("LFE") if "LFE" in names else None


def plan(video: Path, stream: int, mutes: list[dict], *, lay: dict | None = None, threshold_db: float = THRESHOLD_DB,
         transcribe: bool = True, model: str | None = None, forced: list[dict] | None = None,
         log=sys.stderr, memo: dict | None = None) -> dict:
    """Which mutes need the non-centre channels silenced too.

    Returns {"others": [ {"start","end","why"}...], "segments": n, "level": n, "heard": n,
    "forced": n, "transcribed": bool, "ratio_db": {median, p90, max}}. `forced` are spans that must
    always be muted on every channel (segments the reviewer or a verification pass marked so)."""
    lay = lay or media.audio_layout(video, stream)
    if lay.get("centre") is None:
        return {"others": [], "skipped": "no centre channel"}
    centre, lfe, nch = lay["centre"], _lfe_index(lay.get("ffmpeg_layout")), lay["channels"]
    marked: list[dict] = []
    windows: list[tuple[dict, np.ndarray, dict]] = []
    memo = memo if memo is not None else {}   # (start, end) -> why it needs the other channels, or None
    for m in mutes:
        a, b = float(m["start"]), float(m["end"])
        if (round(a, 3), round(b, 3)) in memo:
            continue
        win = read_window(video, stream, a, b - a, nch)
        if win.shape[0] < 16:
            continue
        lv = window_levels(win, centre, lfe)
        windows.append((m, win, lv))
        if lv["others_db"] < SILENT_DB and lv["centre_db"] < SILENT_DB:
            continue
        if lv["ratio_db"] > threshold_db:
            why = f"level {lv['ratio_db']:+.0f} dB vs centre"
            marked.append({"start": a, "end": b, "why": why})
            memo[(round(a, 3), round(b, 3))] = why
    n_level = len(marked)

    n_heard = 0
    did_transcribe = False
    rest = [(m, lv) for m, _w, lv in windows if not any(x["start"] == m["start"] for x in marked)]
    if transcribe and rest:
        try:
            heard = _heard_in_others(video, stream, [m for m, _ in rest], centre, lfe, nch, model, log)
            did_transcribe = True
        except Exception as e:  # no whisper, no GPU, anything: the level test alone then decides
            print(f"[centre] channel-group transcription skipped ({e}); using the level test only",
                  file=log, flush=True)
            heard = set()
        for m, _lv in rest:
            key = (round(float(m["start"]), 3), round(float(m["end"]), 3))
            if id(m) in heard:
                n_heard += 1
                why = "a listed word is heard in the other channels"
                marked.append({"start": float(m["start"]), "end": float(m["end"]), "why": why})
                memo[key] = why
            elif did_transcribe:
                memo[key] = None
    n_level = sum(1 for x in marked if x["why"].startswith("level"))
    for k, why in memo.items():    # decisions made in an earlier round
        if why and not any(abs(x["start"] - k[0]) < 1e-6 and abs(x["end"] - k[1]) < 1e-6 for x in marked):
            marked.append({"start": k[0], "end": k[1], "why": why})
    n_forced = 0
    for f in forced or []:
        if not any(x["start"] <= f["start"] and f["end"] <= x["end"] for x in marked):
            marked.append({"start": float(f["start"]), "end": float(f["end"]), "why": "set to mute everything"})
            n_forced += 1
    marked.sort(key=lambda x: x["start"])
    ratios = [lv["ratio_db"] for _m, _w, lv in windows if lv["centre_db"] > SILENT_DB]
    stats = ({"median": round(float(np.median(ratios)), 1), "p90": round(float(np.percentile(ratios, 90)), 1),
              "max": round(float(max(ratios)), 1)} if ratios else {})
    return {"others": marked, "segments": len(mutes), "level": n_level, "heard": n_heard, "forced": n_forced,
            "transcribed": did_transcribe, "threshold_db": threshold_db, "ratio_db": stats}


def _heard_in_others(video, stream, mutes, centre, lfe, nch, model, log) -> set[int]:
    """ids of the mutes in whose window a listed word is heard in the non-centre channels."""
    from . import whispercpp
    from .profanity import match_words
    from .wordlist import WordList
    wl = WordList.load()
    parts, offsets, pos = [], [], 0.0
    sil = np.zeros(int(GAP * RATE), np.float32)
    for m in mutes:
        t0 = max(0.0, float(m["start"]) - CONTEXT)
        win = read_window(video, stream, t0, float(m["end"]) + CONTEXT - t0, nch)
        x = others_mono(win, centre, lfe).astype(np.float32)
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
