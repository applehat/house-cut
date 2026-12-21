"""Render a cleaned edition with FFmpeg (+ OpenCV for region blur) and matching subtitles.

Video paths
-----------
* no cuts, no blur : video stream-copied (-c:v copy)
* cuts             : frame-accurate trim + concat of kept ranges (needs re-encode)
* blur             : frames piped through OpenCV which blurs only the NudeNet boxes
Cuts always re-encode; so does blur. Mutes only touch audio.
Mutes use volume=enable='between(t,a,b)' on the ORIGINAL timeline (timestamps are
shifted back inside each trimmed piece), or a bleep tone is mixed in.

Subtitles: every embedded text stream and sidecar is cleaned as the review says
(subclean: muted words become *****, clean words or are removed; kept words stay;
muted crude sentences become [...]), retimed after cuts, cues inside cuts dropped,
then embedded in the output MKV and written as sidecars named like the edition.
"""
from __future__ import annotations

import json
import re
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from . import encoders, media
from .blur import BlurPlan
from .edl import load_segments
from .segments import merge
from . import subtitles as subs_mod
from .wordlist import DEFAULT_TIERS, WordList

EDITION_RE = re.compile(r"\s*\{edition-[^}]*\}", re.I)


def edition_output_path(video: Path, edition: str = "Clean", out_dir: Path | None = None,
                        ext: str = ".mkv") -> Path:
    stem = EDITION_RE.sub("", video.stem).strip()
    return (out_dir or video.parent) / f"{stem} {{edition-{edition}}}{ext}"


def _audio_encoder(codec: str | None, container: str) -> list[str]:
    if container != ".mp4" and codec in ("ac3", "eac3"):
        return ["-c:a", codec, "-b:a", "448k"]
    return ["-c:a", "aac", "-b:a", "256k"]


def _mute_expr(mutes: list[dict]) -> str:
    return "+".join(f"between(t,{s['start']:.3f},{s['end']:.3f})" for s in mutes)


def kept_ranges(skips: list[dict], dur: float) -> list[tuple[float, float]]:
    kept = []
    pos = 0.0
    for s in skips:
        if s["start"] > pos + 0.001:
            kept.append((pos, s["start"]))
        pos = max(pos, s["end"])
    if pos < dur - 0.001:
        kept.append((pos, dur))
    return kept


def in_ranges(t: float, ranges: list[dict]) -> bool:
    return any(r["start"] <= t < r["end"] for r in ranges)


def build(video: Path, tmp_video: Path, mutes: list[dict], skips: list[dict], blur: bool, *,
          enc: dict, bleep: bool = False, bleep_freq: int = 1000, bleep_level: float = 0.25,
          container: str = ".mkv") -> tuple[list[str], dict, dict]:
    """Build the main ffmpeg command. Returns (cmd, notes, pipe_info)."""
    info = media.probe(video)
    vs = [s for s in info["streams"] if s["codec_type"] == "video"
          and not s.get("disposition", {}).get("attached_pic")][0]
    astreams = [s for s in info["streams"] if s["codec_type"] == "audio"]
    dur = float(info["format"].get("duration") or media.duration(video))
    na = len(astreams)
    mute_needed = bool(mutes) and na > 0
    expr = _mute_expr(mutes) if mutes else None
    notes: dict = {}
    pipe: dict = {}

    cmd = ["ffmpeg", "-hide_banner", "-v", "error", "-stats", "-y"]
    fc: list[str] = []

    if blur:
        # input 0: raw frames from our OpenCV pass; input 1: original (audio)
        w, h = int(vs["width"]), int(vs["height"])
        fps = vs.get("avg_frame_rate") or vs.get("r_frame_rate") or "24"
        cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", fps, "-i", "-",
                "-i", str(video)]
        vin, ain = "0:v", "1"
        pipe = {"width": w, "height": h, "fps": fps}
        notes["video"] = f"re-encode (region blur{', cuts' if skips else ''}) with {enc['encoder']}"
    else:
        cmd += encoders.input_args(enc) if (skips) else []
        cmd += ["-i", str(video)]
        vin, ain = "0:v:0", "0"
        notes["video"] = f"re-encode (frame-accurate cuts) with {enc['encoder']}" if skips else "copy"

    if blur:
        cmd_pre = encoders.input_args(enc)
        # vaapi device must precede inputs; simplest is to insert at start
        if cmd_pre:
            cmd = cmd[:6] + cmd_pre + cmd[6:]

    sine_idx = None
    if bleep and mute_needed:
        sine_idx = 2 if blur else 1
        cmd += ["-f", "lavfi", "-i", f"sine=frequency={bleep_freq}:sample_rate=48000"]

    a_out: list[str] = []
    if skips:
        kept = kept_ranges(skips, dur)
        n = len(kept)
        if n == 0:
            raise SystemExit("Skip ranges cover the whole video")
        if not blur:
            if n > 1:
                fc.append(f"[{vin}]split={n}" + "".join(f"[vs{i}]" for i in range(n)))
            for i, (a, b) in enumerate(kept):
                src = f"[vs{i}]" if n > 1 else f"[{vin}]"
                fc.append(f"{src}trim=start={a:.3f}:end={b:.3f},setpts=PTS-STARTPTS[v{i}]")
        if n > 1:
            for ai in range(na):
                fc.append(f"[{ain}:a:{ai}]asplit={n}" + "".join(f"[as{ai}_{i}]" for i in range(n)))
        for i, (a, b) in enumerate(kept):
            for ai in range(na):
                src = f"[as{ai}_{i}]" if n > 1 else f"[{ain}:a:{ai}]"
                chain = f"{src}atrim=start={a:.3f}:end={b:.3f},asetpts=PTS-STARTPTS"
                if mute_needed:
                    chain += (f",asetpts=PTS+{a:.3f}/TB,volume=enable='{expr}':volume=0,"
                              f"asetpts=PTS-STARTPTS")
                fc.append(chain + f"[p{ai}_{i}]")
        if n > 1:
            if blur:
                seq = "".join("".join(f"[p{ai}_{i}]" for ai in range(na)) for i in range(n))
                if na:
                    fc.append(seq + f"concat=n={n}:v=0:a={na}" + "".join(f"[am{ai}]" for ai in range(na)))
            else:
                seq = "".join(f"[v{i}]" + "".join(f"[p{ai}_{i}]" for ai in range(na)) for i in range(n))
                fc.append(seq + f"concat=n={n}:v=1:a={na}[vout]" + "".join(f"[am{ai}]" for ai in range(na)))
        else:
            if not blur:
                fc.append("[v0]null[vout]")
            for ai in range(na):
                fc.append(f"[p{ai}_0]anull[am{ai}]")
        a_out = [f"[am{ai}]" for ai in range(na)]
        notes["audio"] = "re-encode" if na else "none"
        notes["kept_ranges"] = [(round(a, 3), round(b, 3)) for a, b in kept]
    elif mute_needed:
        for ai in range(na):
            fc.append(f"[{ain}:a:{ai}]volume=enable='{expr}':volume=0[am{ai}]")
        a_out = [f"[am{ai}]" for ai in range(na)]
        notes["audio"] = "re-encode (mutes)"
    else:
        notes["audio"] = "copy" if na else "none"

    if sine_idx is not None:
        fc.append((f"[{sine_idx}:a]asplit={na}" + "".join(f"[bs{ai}]" for ai in range(na))) if na > 1
                  else f"[{sine_idx}:a]anull[bs0]")
        outs = []
        for ai in range(na):
            tone = f"[bs{ai}]volume=enable='{expr}':volume={bleep_level},volume=enable='not({expr})':volume=0"
            if skips:
                tone += "".join(f",aselect='not(between(t,{s['start']:.3f},{s['end']:.3f}))'" for s in skips)
                tone += ",asetpts=N/SR/TB"
            fc.append(tone + f"[bl{ai}]")
            fc.append(f"{a_out[ai]}[bl{ai}]amix=inputs=2:duration=first:normalize=0[ab{ai}]")
            outs.append(f"[ab{ai}]")
        a_out = outs
        notes["bleep"] = True

    reencode_video = bool(skips or blur)
    if reencode_video and enc["pre_filters"]:
        src = "[vout]" if (skips and not blur) else f"[{vin}]"
        fc.append(src + ",".join(enc["pre_filters"]) + "[vhw]")
        vmap = "[vhw]"
    else:
        vmap = "[vout]" if (skips and not blur) else vin

    if fc:
        cmd += ["-filter_complex", ";".join(fc)]
    cmd += ["-map", vmap]
    if na:
        if a_out:
            for lab in a_out:
                cmd += ["-map", lab]
        else:
            cmd += ["-map", f"{ain}:a?"]
    cmd += ["-map_metadata", f"{ain}"]
    if reencode_video:
        cmd += ["-c:v", enc["encoder"], *enc["args"]]
        if skips:
            cmd += ["-map_chapters", "-1"]
    else:
        cmd += ["-c:v", "copy"]
        cmd += ["-map_chapters", ain]
    if na and a_out:
        cmd += _audio_encoder(astreams[0].get("codec_name"), container)
    elif na:
        cmd += ["-c:a", "copy"]
    cmd += ["-f", "matroska" if container == ".mkv" else "mp4", str(tmp_video)]
    return cmd, notes, pipe


def _blur_pipe(video: Path, proc: subprocess.Popen, plan: BlurPlan, skips: list[dict],
               method: str, strength: float) -> int:
    """Decode original frames, drop cut frames, blur, write to encoder stdin."""
    import av
    n = 0
    with av.open(str(video)) as c:
        st = c.streams.video[0]
        tb = st.time_base
        for frame in c.decode(st):
            t = float(frame.pts * tb) if frame.pts is not None else float(frame.time or 0)
            if skips and in_ranges(t, skips):
                continue
            img = frame.to_ndarray(format="bgr24")
            if plan.active:
                img = plan.apply(np.ascontiguousarray(img), t, method, strength)
            proc.stdin.write(img.tobytes())
            n += 1
    proc.stdin.close()
    return n


def render(video: str | Path, edl: str | Path, out: str | Path | None = None, edition: str = "Clean",
           out_dir: str | None = None, bleep: bool = False, ext: str = ".mkv", force: bool = False,
           dry_run: bool = False, encoder: str = "auto", out_codec: str = "auto",
           blur_method: str = "gaussian", blur_strength: float = 1.0, blur_boxes: str = "interpolate",
           blur_margin: float = 0.15, subtitles: bool = True, sidecar: bool = True,
           mask_subs: bool = True, wordlist: str | None = None, tiers: list[str] | None = None, force_unapproved: bool = False,
           subtitle_style: str | None = None, substitutions: str | None = None,
           log=sys.stderr) -> dict:
    video = Path(video)
    from . import review as review_mod
    from .segments import read_json
    edl_p = Path(edl)
    review_status = None
    doc = None
    if edl_p.suffix.lower() == ".json":
        doc = read_json(edl_p)
        if doc.get("schema") == review_mod.SCHEMA:
            errs = review_mod.validate(doc)
            if errs:
                raise SystemExit("Review file has problems:\n  " + "\n  ".join(errs))
            review_status = doc.get("status")
            if review_status != "approved" and not force_unapproved and not dry_run:
                raise SystemExit(
                    f"Refusing to render: {edl_p.name} is '{review_status}', not 'approved'. "
                    "Review it, then run: cleanfilter approve <review.json>  (or pass --force to override)")
            segs = review_mod.to_render_segments(doc)
        else:
            doc = None
            if not force_unapproved and not dry_run:
                raise SystemExit("Refusing to render from a detector JSON that is not a review file; "
                                 "run 'cleanfilter analyze' first, or pass --force.")
            segs = load_segments(edl)
    else:
        if not force_unapproved and not dry_run:
            raise SystemExit("Refusing to render from an EDL without review approval; pass the approved "
                             "review JSON, or pass --force.")
        segs = load_segments(edl)
    mutes = merge([dict(s) for s in segs if s["action"] == "mute"], gap=0.0)
    skips = merge([{"start": s["start"], "end": s["end"], "action": "skip"} for s in segs if s["action"] == "skip"], gap=0.0)
    blurs = [s for s in segs if s["action"] == "blur"]
    out = Path(out) if out else edition_output_path(video, edition, Path(out_dir) if out_dir else None, ext)
    if out.resolve() == video.resolve():
        raise SystemExit("Refusing to overwrite the source video")
    if out.exists() and not force and not dry_run:
        raise SystemExit(f"Output exists: {out} (use --force to overwrite)")

    info = media.probe(video)
    vcodec = next(s["codec_name"] for s in info["streams"] if s["codec_type"] == "video")
    enc = encoders.choose(vcodec, encoder, out_codec) if (skips or blurs) else {"encoder": "copy", "hw": False, "pre_filters": []}

    with tempfile.TemporaryDirectory(prefix="cleanfilter-", dir=str(out.parent) if out.parent.exists() else None) as td:
        tdp = Path(td)
        tmp_video = tdp / f"main{ext}"
        cmd, notes, pipe = build(video, tmp_video, mutes, skips, bool(blurs), enc=enc, bleep=bleep,
                                 container=ext)
        pretty = "ffmpeg " + " ".join(shlex.quote(c) for c in cmd[1:])
        if dry_run:
            return {"command": pretty, "notes": notes, "output": str(out), "encoder": enc["encoder"]}
        out.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        print(pretty, file=log)
        if blurs:
            plan = BlurPlan(blurs, mode=blur_boxes, margin=blur_margin)
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            try:
                frames = _blur_pipe(video, proc, plan, skips, blur_method, blur_strength)
            except BrokenPipeError:
                frames = -1
            rc = proc.wait()
            if rc != 0:
                raise SystemExit(f"ffmpeg failed with code {rc}")
            notes["frames_written"] = frames
            if any(not s.get("samples") for s in blurs):
                notes["blur_warning"] = "some blur segments had no boxes (e.g. from an .edl); those ranges were fully blurred"
        else:
            subprocess.run(cmd, check=True)
        t_main = time.time() - t0

        # ---- subtitles
        sub_report = []
        sub_files: list[tuple[Path, dict]] = []
        skipped_subs: list[dict] = []
        if subtitles:
            from . import subclean
            # tiers: explicit > the tiers the film was analysed with > default
            wl_tiers = tiers if tiers is not None else (((doc or {}).get("analysis") or {}).get("tiers") or DEFAULT_TIERS)
            wl = WordList.load(wordlist, wl_tiers) if mask_subs else None
            style = subclean.style_for(doc, subtitle_style)
            smap = subclean.SubstitutionMap.load(substitutions) if style in ("clean", "playful") else None
            # review segments incl. "keep" decide which subtitle words are cleaned
            sub_segs = doc.get("segments", []) if doc is not None else segs
            sources, skipped_subs = subs_mod.process_sources(video, skips, wl, mask_subs, segments=sub_segs,
                                                             style=style, subs_map=smap)
            for i, src in enumerate(sources):
                p = tdp / f"sub{i}.srt"
                p.write_text(subs_mod.write_srt(src["cues"]), encoding="utf-8")
                sub_files.append((p, src))
                sub_report.append({"origin": src["origin"], "language": src.get("language"), **src["stats"]})

        # ---- sidecars
        sidecar_paths = []
        if subtitles and sidecar and sub_files:
            base = out.with_suffix("")
            used: set[str] = set()
            for i, (p, src) in enumerate(sub_files):
                lang = (src.get("language") or "").lower()
                if len(sub_files) == 1 or not lang or lang == "und":
                    sp = base.parent / f"{base.name}.srt"
                else:
                    sp = base.parent / f"{base.name}.{lang}.srt"
                if str(sp) in used:  # two tracks with the same language
                    sp = base.parent / f"{base.name}.{lang or 'und'}{i + 1}.srt"
                used.add(str(sp))
                sp.write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
                sidecar_paths.append(str(sp))

        # ---- mux subtitles into the container
        if sub_files and ext == ".mkv":
            mcmd = ["ffmpeg", "-hide_banner", "-v", "error", "-y", "-i", str(tmp_video)]
            for p, _ in sub_files:
                mcmd += ["-i", str(p)]
            mcmd += ["-map", "0", "-map_metadata", "0", "-map_chapters", "0"]
            for i in range(len(sub_files)):
                mcmd += ["-map", f"{i + 1}:0"]
            mcmd += ["-c", "copy", "-c:s", "srt"]
            for i, (_, src) in enumerate(sub_files):
                if src.get("language"):
                    mcmd += [f"-metadata:s:s:{i}", f"language={src['language']}"]
                title = src.get("title") or "Clean"
                mcmd += [f"-metadata:s:s:{i}", f"title={title}"]
            mcmd.append(str(out))
            subprocess.run(mcmd, check=True)
        else:
            tmp_video.replace(out)
        el = time.time() - t0

    return {"review_status": review_status, "output": str(out), "mutes": len(mutes), "skips": len(skips), "blurs": len(blurs),
            "encoder": enc["encoder"], "elapsed_s": round(el, 2), "main_pass_s": round(t_main, 2),
            "notes": notes, "command": pretty, "subtitles": sub_report,
            "subtitles_skipped": skipped_subs, "sidecars": sidecar_paths,
            "output_duration": round(media.duration(out), 3)}
