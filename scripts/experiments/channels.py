"""Does muting only the centre channel hide a profane word?  (audio only; see docs/multipass-report.md)

    python scripts/experiments/channels.py WORKDIR VIDEO STEP [STEP...]

WORKDIR is the same directory scripts/experiments/multipass.py used (it needs pass-baseline.json).

Steps:
  extract   decode audio stream 0 (7.1) once to WORKDIR/multi.wav (16-bit) and make mono 16 kHz
            mixes of each channel group: centre (FC), front (FL+FR), surround (BL+BR+SL+SR)
  groups    transcribe each group with the same model and settings as the baseline, then for every
            baseline hit record which groups also contain a listed word within 2 s
  windows   pick ~20 hits (evenly spaced plus the ones where non-centre groups are strongest), cut a
            window around each from multi.wav, measure per-channel RMS inside the segment, and
            build two stitched stereo-downmix tracks: control (nothing muted) and fc-muted (only FC
            muted over the segment); transcribe both and check whether the word is still heard
  score     print the numbers (also written to WORKDIR/channels-summary.json)
"""
from __future__ import annotations

import json
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cleanfilter import media, whispercpp  # noqa: E402
from cleanfilter.profanity import match_words  # noqa: E402
from cleanfilter.segments import merge  # noqa: E402
from cleanfilter.wordlist import WordList  # noqa: E402

CH = ["FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR"]  # ffmpeg 7.1 order
GROUPS = {
    "centre": "c0=FC",
    "front": "c0=0.5*FL+0.5*FR",
    "surround": "c0=0.25*BL+0.25*BR+0.25*SL+0.25*SR",
}
PAD_B, PAD_A = 0.08, 0.12
RATE = 48000
CTX = 4.0  # seconds of context around each sampled segment
GAP = 3.0  # silence between stitched windows


def sh(cmd):
    subprocess.run(cmd, check=True)


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8")) if Path(p).exists() else None


def jsave(p, o):
    Path(p).write_text(json.dumps(o, indent=1), encoding="utf-8")


def near(a, b, tol=2.0):
    return a["start"] - tol <= b["end"] and b["start"] <= a["end"] + tol


def transcribe_hits(wav: Path, wl, model="large-v3-turbo"):
    words, meta = whispercpp.transcribe(wav, model, language="en", vad=True)
    return merge(match_words(words, wl, PAD_B, PAD_A), gap=0.05), meta, words


_DATA_OFFSET: dict[str, int] = {}


def _data_offset(multi: Path) -> int:
    """Byte offset of the PCM data in a (possibly > 4 GB, so unreadable by `wave`) WAV file."""
    k = str(multi)
    if k not in _DATA_OFFSET:
        with open(multi, "rb") as f:
            head = f.read(4096)
        _DATA_OFFSET[k] = head.index(b"data") + 8
    return _DATA_OFFSET[k]


def read_window(multi: Path, start: float, dur: float) -> np.ndarray:
    """float32 array (frames, 8) from multi.wav (16-bit, 8 channels, 48 kHz)."""
    frame = 16  # bytes per 8-channel frame
    off = _data_offset(multi) + max(0, int(start * RATE)) * frame
    with open(multi, "rb") as f:
        f.seek(off)
        raw = f.read(int(dur * RATE) * frame)
    n = len(raw) // frame
    return np.frombuffer(raw[: n * frame], np.int16).reshape(-1, 8).astype(np.float32) / 32768.0


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)) + 1e-12))


def downmix_mono16k(multi_win: np.ndarray, fc_gain: np.ndarray | None = None) -> np.ndarray:
    """Stereo downmix of a 7.1 window (ITU-style: FC and surrounds at -3 dB, LFE dropped), then mono,
    then resample 48k -> 16k by 3-sample mean (adequate for ASR input)."""
    x = multi_win.copy()
    if fc_gain is not None:
        x[:, 2] *= fc_gain
    k = 0.7071
    left = x[:, 0] + k * x[:, 2] + k * 0.5 * (x[:, 4] + x[:, 6])
    right = x[:, 1] + k * x[:, 2] + k * 0.5 * (x[:, 5] + x[:, 7])
    mono = 0.5 * (left + right)
    n = len(mono) // 3 * 3
    return mono[:n].reshape(-1, 3).mean(axis=1)


def write_wav16(path: Path, x: np.ndarray):
    x = np.clip(x, -1, 1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((x * 32767).astype(np.int16).tobytes())


def main():
    work, video, steps = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    wl = WordList.load()
    multi = work / "multi.wav"
    base = jload(work / "pass-baseline.json")
    for step in steps:
        if step == "extract":
            if not multi.exists():
                sh(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-map", f"0:a:{media.pick_audio_stream(video)}", "-vn",
                    "-ar", str(RATE), "-c:a", "pcm_s16le", str(multi)])
            for g, expr in GROUPS.items():
                out = work / f"grp-{g}.wav"
                if not out.exists():
                    sh(["ffmpeg", "-v", "error", "-y", "-i", str(multi), "-af", f"pan=mono|{expr}",
                        "-ar", "16000", "-c:a", "pcm_s16le", str(out)])
        elif step == "groups":
            res = jload(work / "channels-groups.json") or {}
            for g in GROUPS:
                if g in res:
                    continue
                h, meta, _ = transcribe_hits(work / f"grp-{g}.wav", wl)
                res[g] = {"hits": h, "elapsed_s": meta["transcribe_s"]}
                jsave(work / "channels-groups.json", res)
                print(g, len(h), "hits")
        elif step == "windows":
            windows(work, multi, base, wl)
        elif step == "score":
            score(work, base)
        else:
            raise SystemExit(f"unknown step {step}")


def window_stats(multi, seg):
    a = read_window(multi, seg["start"], seg["end"] - seg["start"])
    if len(a) < 100:
        return None
    r = [rms(a[:, i]) for i in range(8)]
    fc = r[2]
    other = float(np.sqrt(np.mean(np.square([r[0], r[1], r[4], r[5], r[6], r[7]]))))
    return {"rms": {c: round(v, 5) for c, v in zip(CH, r)},
            "residue_db": round(20 * np.log10(other / max(fc, 1e-9)), 1),
            "front_db": round(20 * np.log10(max(np.sqrt(0.5 * (r[0] ** 2 + r[1] ** 2)), 1e-9) / max(fc, 1e-9)), 1),
            "surround_db": round(20 * np.log10(max(np.sqrt(np.mean([r[i] ** 2 for i in (4, 5, 6, 7)])), 1e-9)
                                                / max(fc, 1e-9)), 1)}


def windows(work, multi, base, wl):
    groups = jload(work / "channels-groups.json")
    hits = base["hits"]
    stats = [window_stats(multi, h) for h in hits]
    for h, s in zip(hits, stats):
        h["_s"] = s
    usable = [h for h in hits if h["_s"]]
    # 12 evenly spaced + the 8 with the strongest non-centre content
    step = max(1, len(usable) // 12)
    even = usable[::step][:12]
    rest = sorted((h for h in usable if h not in even), key=lambda h: -h["_s"]["residue_db"])[:8]
    sample = sorted(even + rest, key=lambda h: h["start"])
    kind = {id(h): ("even" if h in even else "worst-residue") for h in sample}

    ctrl, muted, wide, offsets = [], [], [], []
    pos = 0.0
    sil = np.zeros(int(GAP * 16000), np.float32)
    for h in sample:
        t0 = max(0.0, h["start"] - CTX)
        t1 = h["end"] + CTX
        win = read_window(multi, t0, t1 - t0)
        g = np.ones(len(win), np.float32)
        a, b = int((h["start"] - t0) * RATE), int((h["end"] - t0) * RATE)
        g[a:b] = 0.0
        gw = np.ones(len(win), np.float32)  # "wide": +-0.5 s margin, removes timing error from the test
        gw[max(0, a - RATE // 2):b + RATE // 2] = 0.0
        c = downmix_mono16k(win)
        m = downmix_mono16k(win, g)
        mw = downmix_mono16k(win, gw)
        offsets.append((pos, pos + len(c) / 16000, h, t0))
        ctrl += [c, sil]
        muted += [m, sil]
        wide += [mw, sil]
        pos += len(c) / 16000 + GAP
    write_wav16(work / "win-control.wav", np.concatenate(ctrl))
    write_wav16(work / "win-fcmuted.wav", np.concatenate(muted))
    write_wav16(work / "win-fcmuted-wide.wav", np.concatenate(wide))
    out = {"sample": []}
    res = {}
    for name in ("control", "fcmuted", "fcmuted-wide"):
        h, meta, words = transcribe_hits(work / f"win-{name}.wav", wl)
        res[name] = (h, words)
    for p0, p1, h, t0 in offsets:
        entry = {"start": round(h["start"], 2), "label": h["label"], "kind": kind[id(h)], **h["_s"]}
        for name, (hh, words) in res.items():
            rel = {"start": h["start"] - t0 + p0, "end": h["end"] - t0 + p0}
            entry[f"{name.replace('-', '_')}_word_heard"] = any(near(x, rel, 0.5) for x in hh if p0 <= x["start"] <= p1)
            # any speech at all left inside the muted segment
            entry[f"{name.replace('-', '_')}_words_in_segment"] = [w.raw for w in words
                                                 if rel["start"] - 0.1 <= w.end and w.start <= rel["end"] + 0.1]
        out["sample"].append(entry)
    jsave(work / "channels-windows.json", out)
    print(json.dumps(out, indent=1)[:5000])


def score(work, base):
    groups = jload(work / "channels-groups.json")
    hits = base["hits"]
    rows = []
    for h in hits:
        rows.append({g: any(near(x, h) for x in groups[g]["hits"]) for g in GROUPS})
    n = len(hits)
    s = {"hits": n}
    for g in GROUPS:
        s[g] = sum(r[g] for r in rows)
    s["centre_only"] = sum(r["centre"] and not r["front"] and not r["surround"] for r in rows)
    s["front_but_not_centre"] = sum(r["front"] and not r["centre"] for r in rows)
    s["surround_but_not_centre"] = sum(r["surround"] and not r["centre"] for r in rows)
    s["in_non_centre_group"] = sum(r["front"] or r["surround"] for r in rows)
    s["in_all_three"] = sum(all(r.values()) for r in rows)
    s["extra_hits_not_in_baseline"] = {g: len([x for x in groups[g]["hits"] if not any(near(x, h) for h in hits)])
                                       for g in GROUPS}
    s["elapsed_s"] = {g: groups[g]["elapsed_s"] for g in GROUPS}
    w = jload(work / "channels-windows.json")
    if w:
        smp = w["sample"]
        s["window_sample"] = {
            "n": len(smp),
            "control_word_heard": sum(e["control_word_heard"] for e in smp),
            "fcmuted_word_heard": sum(e["fcmuted_word_heard"] for e in smp),
            "fcmuted_wide_word_heard": sum(e["fcmuted_wide_word_heard"] for e in smp),
            "fcmuted_any_speech_in_segment": sum(bool(e["fcmuted_words_in_segment"]) for e in smp),
            "residue_db_median": float(np.median([e["residue_db"] for e in smp])),
            "residue_db_max": max(e["residue_db"] for e in smp),
        }
    jsave(work / "channels-summary.json", s)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
