"""Listening clips: the same muted moments with full muting and with centre-aware muting.

    python listen_clips.py VIDEO REVIEW.json OUTDIR [--stream N] [--count 5]

Plans centre-aware muting for the review's mutes (as `render --mute-mode centre` does), picks `count`
moments spread over the film, mostly where the music/effects bed is loud and is left alone by the
centre-aware plan (one where the plan silences every channel), and writes a 10 s stereo AAC clip of each
moment twice: <n>-full-mute.m4a and <n>-centre-aware.m4a. README.txt lists the times and words.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
from cleanfilter import centre, media, render  # noqa: E402
from cleanfilter.segments import merge, read_json  # noqa: E402

LEN = 10.0


def clip(video, stream, start, mutes, others, lay, mode, out):
    sh = lambda ranges: [{"start": max(0.0, r["start"] - start), "end": min(LEN, r["end"] - start)}  # noqa: E731
                         for r in ranges if r["end"] > start and r["start"] < start + LEN]
    m, o = sh(mutes), sh(others)
    names = media.CHANNELS[lay["ffmpeg_layout"]].split()
    k = {n: i for i, n in enumerate(names)}
    left = "+".join(["c%d" % k["FL"], "0.7071*c%d" % k["FC"]] + [f"0.5*c{k[n]}" for n in ("BL", "SL") if n in k])
    right = "+".join(["c%d" % k["FR"], "0.7071*c%d" % k["FC"]] + [f"0.5*c{k[n]}" for n in ("BR", "SR") if n in k])
    stmts = [f"[0:a:{stream}]asetpts=PTS-STARTPTS[in]"]
    stmts += render.mute_graph("[in]", "[m]", render._mute_expr(m), lay if mode == "centre" else None,
                               render._mute_expr(o) if o and mode == "centre" else None, "g")
    stmts.append(f"[m]pan=stereo|c0={left}|c1={right},alimiter=limit=0.95[o]")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.3f}", "-t", f"{LEN}", "-i", str(video),
                    "-filter_complex", ";".join(stmts), "-map", "[o]", "-c:a", "aac", "-b:a", "192k", str(out)],
                   check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("review")
    ap.add_argument("outdir")
    ap.add_argument("--stream", type=int, default=None)
    ap.add_argument("--count", type=int, default=5)
    a = ap.parse_args()
    video, out = Path(a.video), Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    doc = read_json(a.review)
    stream = media.pick_audio_stream(video) if a.stream is None else a.stream
    lay = media.audio_layout(video, stream)
    segs = [s for s in doc["segments"] if s["action"] == "mute"]
    mutes = merge([{"start": float(s["start"]), "end": float(s["end"]), "action": "mute"} for s in segs], gap=0.0)
    pl = centre.plan(video, stream, mutes, lay=lay)
    others = pl["others"]
    print({k: v for k, v in pl.items() if k not in ("others", "windows")})
    import numpy as np
    allw = [w for w in pl["windows"] if w["mix_db"] > -60]
    drop = lambda ws: [w["bed_db"] - w["mix_db"] for w in ws]  # noqa: E731  (dB relative to the original downmix)
    keep = [w for w in allw if not w["others"]]
    stats = {"mutes": len(pl["windows"]), "audible_spans": len(allw), "silenced_on_all_channels": len(allw) - len(keep),
             "left_playing": len(keep),
             "bed_vs_original_db_percentiles_10_50_90": [round(float(x), 1) for x in np.percentile(drop(keep), [10, 50, 90])],
             "bed_level_dbfs_percentiles_10_50_90": [round(float(x), 1) for x in np.percentile([w["bed_db"] for w in keep], [10, 50, 90])],
             "full_mute_level_dbfs": "silence (-inf)", "plan": {k: v for k, v in pl.items() if k not in ("others", "windows")}}
    (out / "levels.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats))
    wins = [w for w in pl["windows"] if w["end"] - w["start"] <= 2.0 and w["start"] > 5]
    dur = float(doc["video"]["duration"])
    picks = []
    for i in range(a.count):
        lo, hi = dur * i / a.count, dur * (i + 1) / a.count
        cand = [w for w in wins if lo <= w["start"] < hi]
        if i == a.count - 1:  # the last moment shows a mute that silences every channel
            cand = [w for w in cand if w["others"]] or cand
        else:
            cand = [w for w in cand if not w["others"] and w["mix_db"] > -45]
        if cand:
            picks.append(max(cand, key=lambda w: w["bed_db"]))
    lines = []
    for n, w in enumerate(picks, 1):
        mid = (w["start"] + w["end"]) / 2
        start = max(0.0, mid - LEN / 2)
        word = next((s.get("label") for s in segs if abs(float(s["start"]) - w["start"]) < 0.5), "?")
        for mode, name in (("all", "full-mute"), ("centre", "centre-aware")):
            clip(video, stream, start, mutes, others, lay, mode, out / f"{n}-{name}.m4a")
        lines.append(f"{n}: film time {start:7.1f}-{start + LEN:7.1f} s ({int(start // 60)}:{int(start % 60):02d}), muted word "
                     f"\"{word}\" at +{w['start'] - start:.1f} s; centre channel {w['centre_db']} dB, other channels "
                     f"{w['others_db']} dB, bed left by centre-aware muting {w['bed_db']} dB (downmix before: {w['mix_db']} dB); "
                     + ("centre-aware plan silences every channel here" if w["others"] else "centre-aware plan leaves the other channels playing"))
    (out / "README.txt").write_text(
        "Muted moments of Deadpool & Wolverine, 10 s each, stereo downmix, AAC.\n"
        "N-full-mute: every channel silenced over the mute (what the renderer does today).\n"
        "N-centre-aware: only the centre (dialogue) channel silenced, the other channels play on, except where the plan\n"
        "silences them too.\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
