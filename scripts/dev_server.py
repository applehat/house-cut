"""Throwaway dev server: synthetic library + realistic review JSON, web app on 127.0.0.1:8790.

Run (from the repo root):
    uv run --no-project --python 3.12 --with fastapi --with uvicorn --with numpy python scripts/dev_server.py

Options:
    --port N    listen on port N instead of 8790
    --lib DIR   also serve this library folder (repeatable)
    --host H    bind address, default 127.0.0.1
    --reset     regenerate the Dev Sample review JSON (video is never regenerated unless missing)

Everything lives under <repo>/.dev (library, review files, previews, output, config).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import random
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEV = REPO / ".dev"
LIB = DEV / "lib"
MOVIES = LIB / "Movies"
DEV_SAMPLE = MOVIES / "Dev Sample (2026)" / "Dev Sample (2026).mkv"
OTHER_FILM = MOVIES / "Other Film (2025)" / "Other Film (2025).mp4"
DEV_SAMPLE_DURATION = 180.0

# Must be set before cleanfilter is imported so nothing is written outside .dev.
os.environ.setdefault("CLEANFILTER_CONFIG", str(DEV / "config"))  # an explicit CLEANFILTER_CONFIG wins
sys.path.insert(0, str(REPO / "src"))


def _run_ffmpeg(args: list[str]) -> None:
    res = subprocess.run(["ffmpeg", "-hide_banner", "-v", "error", "-y", *args],
                         capture_output=True, text=True)
    if res.returncode != 0:
        raise SystemExit(f"ffmpeg failed: {(res.stderr or '').strip()[:500]}")


def _make_video(path: Path, size: str, seconds: int, *, out_args: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    base = [
        "-f", "lavfi", "-i", f"testsrc2=size={size}:rate=24",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
        "-t", str(seconds),
    ]
    tail = ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-ac", "2", *out_args, str(path)]
    print(f"generating {path.relative_to(REPO)} ({size}, {seconds}s)")
    # Burned-in timecode via drawtext; fall back to plain testsrc2 (has its own frame counter).
    if size == "1280x720":
        tc = ("drawtext=text='%{pts\\:hms}':x=20:y=20:fontsize=48:fontcolor=white:"
              "box=1:boxcolor=black@0.5")
        try:
            _run_ffmpeg([*base, "-vf", tc, *tail])
            return
        except SystemExit as e:
            print(f"drawtext unavailable, using plain testsrc2: {e}")
    _run_ffmpeg([*base, *tail])


def ensure_videos() -> None:
    if not DEV_SAMPLE.exists():
        _make_video(DEV_SAMPLE, "1280x720", 180, out_args=[])
    if not OTHER_FILM.exists():
        _make_video(OTHER_FILM, "640x360", 20, out_args=["-movflags", "+faststart"])


def build_dev_sample_review() -> dict:
    """Deterministic synthetic review: 28 profanity + 6 nudity segments."""
    rng = random.Random(20260)
    tiers = ["strong", "moderate", "blasphemy"]
    labels = ["dang", "heck", "darn it", "crud", "gosh"]
    subtitle_idx = {2, 7, 11, 16, 21, 26}  # six low-confidence subtitle-only hits
    segs: list[dict] = []

    span = 170.0 / 28
    for i in range(28):
        start = 5.0 + i * span + rng.uniform(0.0, span * 0.5)
        dur = rng.uniform(0.4, 1.2)
        start = round(start, 3)
        end = round(min(start + dur, DEV_SAMPLE_DURATION - 1), 3)
        tier = tiers[i % 3]
        label = labels[(i * 2) % len(labels)]
        if i in subtitle_idx:
            conf, src = 0.40, "subtitles"
        else:
            conf, src = round(rng.uniform(0.90, 0.99), 3), "whisper"
        segs.append({
            "start": start, "end": end, "action": "mute", "suggested_action": "mute",
            "category": "profanity", "confidence": conf,
            "reason": f'{tier} language: "{label}" ({src})',
            "label": label, "tier": tier,
        })

    # Six nudity segments: four short (blur), two long (cut).
    nudity_plan = [
        (38.0, 1.5, "blur", "FEMALE_BREAST_EXPOSED"),
        (62.0, 3.0, "blur", "BUTTOCKS_EXPOSED"),
        (88.0, 2.2, "blur", "FEMALE_BREAST_EXPOSED"),
        (101.0, 12.0, "cut", "BUTTOCKS_EXPOSED"),
        (131.0, 4.5, "blur", "FEMALE_BREAST_EXPOSED"),
        (154.0, 9.0, "cut", "FEMALE_BREAST_EXPOSED"),
    ]
    for start, dur, action, label in nudity_plan:
        end = round(start + dur, 3)
        conf = round(rng.uniform(0.50, 0.80), 3)
        samples = []
        k = 0
        while True:
            t = round(start + k * 0.5, 3)
            if t >= end:
                break
            drift = 0.01 * k
            x1 = round(0.30 + drift, 4)
            y1 = round(0.35 + drift / 2, 4)
            box = [x1, y1, round(min(x1 + 0.22, 1.0), 4), round(min(y1 + 0.30, 1.0), 4),
                   label, round(max(0.0, conf - 0.02 * (k % 4)), 4)]
            samples.append({"t": t, "boxes": [box]})
            k += 1
        policy = "long / explicit" if action == "cut" else "short / non-explicit"
        segs.append({
            "start": start, "end": end, "action": action, "suggested_action": action,
            "category": "nudity", "confidence": conf,
            "reason": f"nudity: {label} ({len(samples)} sampled frames); policy: {policy}",
            "label": label, "samples": samples,
        })

    segs.sort(key=lambda s: (s["start"], s["end"]))
    order = ["id", "start", "end", "action", "suggested_action", "category", "confidence",
             "reason", "label", "tier", "samples"]
    out = []
    for i, s in enumerate(segs, 1):
        d = {"id": f"s{i:04d}", **s}
        out.append({k: d[k] for k in order if k in d})

    st = DEV_SAMPLE.stat()
    now = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
    return {
        "schema": "cleanfilter-review", "version": 1, "status": "pending_review",
        "video": {"path": str(DEV_SAMPLE.resolve()), "name": DEV_SAMPLE.name,
                  "duration": DEV_SAMPLE_DURATION, "size": st.st_size, "mtime": int(st.st_mtime)},
        "created_at": now, "updated_at": now, "approved_at": None, "approved_by": None,
        "analysis": {"synthetic": True, "generator": "scripts/dev_server.py",
                     "tiers": tiers, "profanity": {"source": "synthetic"}},
        "segments": out,
    }


def ensure_review(reset: bool) -> None:
    from cleanfilter import review  # imported after sys.path/env setup
    from cleanfilter.segments import write_json

    rp = review.review_path_for(DEV_SAMPLE)
    if rp.exists() and not reset:
        print(f"review exists, keeping: {rp.relative_to(REPO)} (pass --reset to regenerate)")
        return
    doc = build_dev_sample_review()
    errs = review.validate(doc)
    if errs:
        raise SystemExit("generated review invalid: " + "; ".join(errs))
    write_json(rp, doc)
    print(f"wrote review: {rp.relative_to(REPO)} ({len(doc['segments'])} segments)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--reset", action="store_true", help="regenerate the Dev Sample review JSON")
    ap.add_argument("--lib", action="append", default=[],
                    help="extra library folder to serve (e.g. a local copy of real titles); repeatable")
    ap.add_argument("--host", default="127.0.0.1", help="bind address (0.0.0.0 to reach it from a phone on the LAN)")
    args = ap.parse_args()

    ensure_videos()
    ensure_review(args.reset)

    from cleanfilter.web import WebSettings, create_app
    import uvicorn

    settings = WebSettings(
        libraries=[MOVIES] + [Path(p) for p in args.lib],
        preview_dir=DEV / "previews",
        output_dir=DEV / "out",
    )
    app = create_app(settings)
    print(f"serving on http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
