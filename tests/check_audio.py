#!/usr/bin/env python3
"""Compare audio loudness of original vs cleaned output in short windows.

Usage: check_audio.py <original> <cleaned> <review.json> [--offset SEC]
Prints RMS (dBFS) per 50 ms window summary inside each mute segment and in the
gaps between them, and estimates where the silence actually starts/ends.
"""
import json
import subprocess
import sys
import numpy as np

def load(path, offset=0.0):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-map", "0:a:0", "-ac", "1", "-ar", "16000",
                          "-f", "s16le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0

def db(x):
    r = float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0
    return 20 * np.log10(r + 1e-9)

def main():
    orig, clean, review = sys.argv[1], sys.argv[2], sys.argv[3]
    a, b = load(orig), load(clean)
    doc = json.load(open(review))
    segs = [s for s in doc["segments"] if s["action"] == "mute"]
    sr = 16000
    win = int(0.01 * sr)
    print(f"{'segment':28s} {'orig dB':>8s} {'clean dB':>9s}  silent_span_in_clean")
    ok = True
    for s in segs:
        i, j = int(s["start"] * sr), int(s["end"] * sr)
        # find silent run around the segment in cleaned audio (10ms windows < -70 dB)
        lo = max(0, i - sr // 2); hi = min(len(b), j + sr // 2)
        silent = [db(b[k:k + win]) < -70 for k in range(lo, hi - win, win)]
        # run containing the middle of the segment
        mid = int(((s["start"] + s["end"]) / 2 * sr - lo) // win)
        st = en = None
        if 0 <= mid < len(silent) and silent[mid]:
            st = mid
            while st > 0 and silent[st - 1]:
                st -= 1
            en = mid
            while en + 1 < len(silent) and silent[en + 1]:
                en += 1
        span = f"{(lo + st * win) / sr:.3f}-{(lo + (en + 1) * win) / sr:.3f}" if st is not None else "NOT SILENT"
        cdb = db(b[i:j])
        if cdb > -60:
            ok = False
        print(f"{s['id']} {s['label'][:18]:18s} {s['start']:6.2f}-{s['end']:6.2f} {db(a[i:j]):8.1f} {cdb:9.1f}  {span}")
    # gaps: audio between mutes should be preserved
    bounds = [0.0] + [x for s in segs for x in (s["start"], s["end"])] + [len(a) / sr]
    diffs = []
    for k in range(0, len(bounds) - 1, 2):
        g0, g1 = bounds[k] + 0.15, bounds[k + 1] - 0.15
        if g1 - g0 > 0.3:
            i, j = int(g0 * sr), int(g1 * sr)
            diffs.append((round(g0, 2), round(g1, 2), round(db(a[i:j]), 1), round(db(b[i:j]), 1)))
    print("gaps (start, end, orig dB, clean dB):")
    for d in diffs:
        print("  ", d)
    print("ALL MUTES SILENT" if ok else "SOME MUTES NOT SILENT")

if __name__ == "__main__":
    main()
