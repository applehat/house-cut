"""Before/after listening clips for muted moments: 10 s stereo AAC, the muted moment in the middle.

Each clip is decoded from 20 s before its start and trimmed (never a bare fast seek), then checked
against a from-the-start 16 kHz mono decode of the same track by cross-correlation; the lag is
reported (it must be 0). "after" silences every channel over the segments of the given profanity
JSON that overlap the clip (as the renderer does with the default all-channel muting); forced cues
for runs are written next to the clip as .srt.

    python listen_clips.py --video FILM --stream 1 --ref-mix mix.wav --segments new.json \
        --times 96,129,... --out DIR [--forced-srt forced.srt]
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from cleanfilter.closepass import FilmAudio
from cleanfilter.wordlist import WordList, normalize


def stars(text: str, wl: WordList) -> str:
    """The forced cue as the default subtitle style shows it: listed words as *****."""
    toks = text.split()
    norm = [normalize(t) for t in toks]
    i = 0
    while i < len(toks):
        m = wl.match_at(norm, i)
        if m:
            for k in range(i, i + m[0]):
                core = normalize(toks[k])
                lead = toks[k][:len(toks[k]) - len(toks[k].lstrip("-\"'(\u266a"))]
                tail = toks[k][len(toks[k].rstrip("!?.,;:\"')")):]
                toks[k] = lead + "*****" + tail if core else toks[k]
            i += m[0]
        else:
            i += 1
    return " ".join(toks)


def fmt(t: float) -> str:
    m, s = divmod(t, 60)
    return f"{int(m)}m{s:05.2f}s".replace(".", "_")


def decode_clip(video: str, stream: int, a: float, dur: float, out: Path, mutes: list[tuple[float, float]]) -> None:
    pre = min(20.0, a)
    af = ["aformat=channel_layouts=stereo"]  # downmix (keeps the centre in both sides)
    if mutes:
        expr = "+".join(f"between(t,{ma - a:.3f},{mb - a:.3f})" for ma, mb in mutes)
        af.append(f"volume=enable='{expr}':volume=0")
    cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{a - pre:.3f}", "-i", video, "-map", f"0:a:{stream}",
           "-ss", f"{pre:.3f}", "-t", f"{dur:.3f}", "-af", ",".join(af), "-c:a", "aac", "-b:a", "192k", str(out)]
    subprocess.run(cmd, check=True)


def lag(clip: Path, ref: FilmAudio, a: float) -> float:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(clip), "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.int16).astype(np.float32)[: 16000 * 4]
    r = ref.window(a - 0.5, a + 4.5, "mix") * 32768
    c = np.correlate(r, x, "valid")
    return round(int(np.argmax(c)) / 16000 - 0.5, 4)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--stream", type=int, required=True)
    p.add_argument("--ref-mix", required=True)
    p.add_argument("--segments", required=True)
    p.add_argument("--times", required=True, help="comma list of film times (s) to centre clips on")
    p.add_argument("--names", help="comma list of short names, same order")
    p.add_argument("--out", required=True)
    p.add_argument("--prefix", default="")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    doc = json.loads(Path(a.segments).read_text(encoding="utf-8"))
    segs = [s for s in doc["segments"] if s.get("action", "mute") == "mute"]
    ref = FilmAudio(Path(a.ref_mix))
    wl = WordList.load(None, None)
    names = a.names.split(",") if a.names else None
    rows = []
    for k, t in enumerate(float(x) for x in a.times.split(",")):
        s0 = t - 5.0
        mutes = [(float(s["start"]), float(s["end"])) for s in segs if float(s["end"]) > s0 and float(s["start"]) < s0 + 10]
        tag = f"{a.prefix}{k + 1:02d}_{fmt(t)}" + (f"_{names[k]}" if names else "")
        before, after = out / f"{tag}_before.m4a", out / f"{tag}_after.m4a"
        decode_clip(a.video, a.stream, s0, 10.0, before, [])
        decode_clip(a.video, a.stream, s0, 10.0, after, mutes)
        lg = lag(before, ref, s0)
        rel = [(round(ma - s0, 2), round(mb - s0, 2)) for ma, mb in mutes]
        notes = [s.get("timing_note") or s.get("timing") or "" for s in segs if float(s["end"]) > s0 and float(s["start"]) < s0 + 10]
        texts = [stars(s.get("line_text") or "", wl) for s in segs if s.get("run") and float(s["end"]) > s0 and float(s["start"]) < s0 + 10]
        if texts:
            srt = "".join(f"{i + 1}\n00:00:{max(0, ma - s0):06.3f} --> 00:00:{min(10, mb - s0):06.3f}\n{tx}\n\n".replace(".", ",")
                          for i, ((ma, mb), tx) in enumerate(zip([(float(s['start']), float(s['end'])) for s in segs
                                                                   if s.get('run') and float(s['end']) > s0 and float(s['start']) < s0 + 10], texts)))
            (out / f"{tag}_forced.srt").write_text(srt, encoding="utf-8")
        rows.append({"clip": tag, "film_start": round(s0, 3), "lag_s": lg, "mutes_in_clip_s": rel,
                     "labels": [s.get("label") for s in segs if float(s["end"]) > s0 and float(s["start"]) < s0 + 10],
                     "timing": notes, "forced_text": texts})
        print(json.dumps(rows[-1], ensure_ascii=False))
    (out / f"{a.prefix}clips.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
