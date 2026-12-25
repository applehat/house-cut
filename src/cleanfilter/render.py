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
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from . import cutplan, encoders, loudness as loud_mod, media, reuse
from . import blur as blur_mod
from .blur import BlurPlan

# source pixel format -> (format with alpha for the blurred layer, overlay format)
_ALPHA_FMT = {"yuv420p": ("yuva420p", "yuv420"), "yuvj420p": ("yuva420p", "yuv420"),
              "yuv420p10le": ("yuva420p10le", "yuv420p10"), "yuv422p": ("yuva422p", "yuv422"),
              "yuv422p10le": ("yuva422p10le", "yuv422p10"), "yuv444p": ("yuva444p", "yuv444"),
              "yuv444p10le": ("yuva444p10le", "yuv444p10")}
from .edl import load_segments
from .segments import merge
from . import subtitles as subs_mod
from .wordlist import DEFAULT_TIERS, WordList

EDITION_RE = re.compile(r"\s*\{edition-[^}]*\}", re.I)


def edition_output_path(video: Path, edition: str = "Clean", out_dir: Path | None = None,
                        ext: str = ".mkv") -> Path:
    stem = EDITION_RE.sub("", video.stem).strip()
    return (out_dir or video.parent) / f"{stem} {{edition-{edition}}}{ext}"


_QUALITY_RE = re.compile(
    r"(?i)[\s._-]*\b(remux|blu-?ray|bd-?rip|br-?rip|web-?dl|web-?rip|hdtv|dvd-?rip|uhd|2160p|1080p|1080i|720p|480p|"
    r"x26[45]|h\.?26[45]|hevc|avc|hdr10\+?|dolby[ .]vision|atmos|truehd|dts(?:-?hd)?|ddp?[ .]?[257]\.[01]|proper|repack)\b.*$")
_EPISODE_RE = re.compile(r"(?i)\bS\d{1,3}[ ._-]?E\d{1,3}(?:[ ._-]?E\d{1,3})*\b|\b\d{1,2}x\d{2}\b")
_YEAR_TITLE_RE = re.compile(r"^(?P<t>.*?\(\d{4}\))")


def plex_stem(video: Path) -> str:
    """The Plex-style name of a file without quality tags: "Title (Year)" for a movie, "Show - S01E02 - Title"
    for an episode. Release tags (Remux-2160p, [WEBDL-1080p], {edition-...}, x265 ...) are dropped."""
    stem = EDITION_RE.sub("", video.stem)
    stem = re.sub(r"\s*[\[{][^\]}]*[\]}]", "", stem).strip()
    ep = _EPISODE_RE.search(stem)
    if ep:
        head, tail = stem[:ep.end()], _QUALITY_RE.sub("", stem[ep.end():])
        stem = f"{head}{tail}"
    else:
        m = _YEAR_TITLE_RE.match(stem)
        stem = m.group("t") if m else _QUALITY_RE.sub("", stem)
    return stem.strip(" ._-") or video.stem


def clean_library_path(video: Path, library_roots: list[Path], clean_root: Path, ext: str = ".mkv") -> Path:
    """Where the clean edition goes in a separate clean library: the same title folder structure as the
    original library, Plex naming, no edition tag.  Movie: <clean>/Title (Year)/Title (Year).mkv.
    Episode: <clean>/Show/Season NN/Show - S01E02 - Title.mkv.  `library_roots` are the configured roots;
    the original is never touched, and the result is always inside `clean_root`."""
    video = Path(video)
    rel_dirs: tuple[str, ...] = ()
    best = None
    for root in library_roots:
        try:
            rel = video.resolve().relative_to(Path(root).resolve())
        except (ValueError, OSError):
            continue
        if best is None or len(rel.parts) < len(best.parts):
            best = rel
    if best is not None:
        rel_dirs = best.parts[:-1]
    stem = plex_stem(video)
    if not _EPISODE_RE.search(video.stem):
        # a movie: the title folder is "Title (Year)" (the original's folder if it has one), the file has the same name
        folder = rel_dirs[-1] if rel_dirs else None
        m = _YEAR_TITLE_RE.match(folder) if folder else None
        if m:
            stem = m.group("t")
        rel_dirs = (stem,)
    bad = re.compile(r'[<>:"|?*\\/]')
    parts = [bad.sub("_", p) for p in rel_dirs if p not in ("", ".", "..")]
    out = Path(clean_root).joinpath(*parts) / (bad.sub("_", stem) + ext)
    return out


def _audio_encoder(codec: str | None, container: str, j: int | None = None, channels: int = 2) -> list[str]:
    """Encoder options for an output audio stream (stream j, or all streams when j is None)."""
    sfx = "" if j is None else f":{j}"
    if container != ".mp4" and codec in ("ac3", "eac3"):
        return [f"-c:a{sfx}", codec, f"-b:a{sfx}", "448k"]
    return [f"-c:a{sfx}", "aac", f"-b:a{sfx}", f"{max(256, 48 * int(channels or 2))}k"]


PICTURES = ("original", "1080p-sdr", "4k-sdr", "4k-hdr")
SOUNDS = ("original", "5.1", "stereo", "both")
HDR_TRANSFERS = ("smpte2084", "arib-std-b67")
# HDR -> SDR on the CPU (zscale + tonemap), after any downscale so it runs on the small picture
TONEMAP = ("zscale=t=linear:npl=100:p=bt709,format=gbrpf32le,tonemap=tonemap=hable:desat=0,"
           "zscale=t=bt709:m=bt709:r=tv,format=yuv420p")
PICTURE_QUALITY = {"1080p-sdr": 22, "4k-sdr": 22, "4k-hdr": 24}


def default_picture() -> str:
    v = (os.environ.get("CLEANFILTER_PICTURE") or "1080p-sdr").strip().lower()
    return v if v in PICTURES else "1080p-sdr"


# Stereo for TVs and sound bars: the dialogue channel goes into both sides at full level (the usual downmix
# turns it down, and speech in a cinema mix is quiet to begin with), with a limiter against clipping.
# On one film this measured 2 dB louder overall than its 5.1 track, and the owner could hear the speech.
STEREO_MIX = "aformat=channel_layouts=5.1(side),pan=stereo|c0=FL+FC+0.5*SL|c1=FR+FC+0.5*SR,alimiter=limit=0.95:level=false"


def default_sound() -> str:
    v = (os.environ.get("CLEANFILTER_SOUND") or "both").strip().lower()
    return v if v in SOUNDS else "both"


def picture_plan(vs: dict, picture: str) -> dict:
    """What the picture profile does to this video stream: {"filters": [...], "tags": [...], "reencode": bool,
    "quality": int | None, "note": str}. A source that already fits the profile is left alone (copied when
    nothing else touches the picture)."""
    w, h = int(vs.get("width") or 0), int(vs.get("height") or 0)
    hdr = (vs.get("color_transfer") or "") in HDR_TRANSFERS
    plan = {"filters": [], "tags": [], "reencode": False, "quality": None, "note": "as the source",
            "size": None, "tonemap": False, "deep": "10" in (vs.get("pix_fmt") or "")}
    if picture not in PICTURES or picture == "original" or not w or not h:
        return plan
    small = picture == "1080p-sdr" and (w > 1920 or h > 1080)
    sdr = picture in ("1080p-sdr", "4k-sdr") and hdr
    if small:
        if w * 1080 >= h * 1920:    # as wide as 16:9 or wider: the width decides
            tw, th = 1920, max(2, int(round(h * 1920 / w / 2)) * 2)
        else:
            th, tw = 1080, max(2, int(round(w * 1080 / h / 2)) * 2)
        plan["filters"].append(f"zscale=w={tw}:h={th}:f=bicubic" if sdr else f"scale={tw}:{th}:flags=bicubic")
        plan["size"] = (tw, th)
    if sdr:
        plan["tonemap"] = True
        plan["filters"].append(TONEMAP)
        plan["tags"] = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
    if small or sdr or (picture == "4k-hdr" and (w > 1920 or h > 1080)):
        plan["reencode"] = True
        plan["quality"] = PICTURE_QUALITY[picture]
        plan["note"] = {"1080p-sdr": "1080p" if not sdr else "1080p SDR", "4k-sdr": "SDR", "4k-hdr": "lower bitrate"}[picture]
    return plan


def gpu_picture(pic: dict, gpu: dict) -> tuple[list[str], list[str]] | None:
    """(input options, filters) that do the picture profile on the NVIDIA card: the film is decoded
    by NVDEC, scaled there, tone-mapped with OpenCL and handed back as ordinary frames for the filters
    that follow (blanked scenes) and the encoder. None when the plan needs OpenCL and there is none."""
    if pic["tonemap"] and gpu.get("opencl") is None:
        return None
    opts = []
    if pic["tonemap"]:
        dev = gpu["opencl"]
        opts += ["-init_hw_device", "opencl=ocl" + (f":{dev}" if dev else ""), "-filter_hw_device", "ocl"]
    opts += ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
    fmt = "p010le" if pic["deep"] else "nv12"
    f = []
    if pic["size"]:
        f.append(f"scale_cuda={pic['size'][0]}:{pic['size'][1]}:format={fmt}")
    f += ["hwdownload", f"format={fmt}"]
    if pic["tonemap"]:
        f += ["hwupload", "tonemap_opencl=tonemap=hable:desat=0:t=bt709:m=bt709:p=bt709:format=nv12",
              "hwdownload", "format=nv12"]
    return opts, f


def _with_quality(args: list[str], q: int | None) -> list[str]:
    """Encoder arguments with the constant-quality value replaced (-cq, -crf, -global_quality or -qp)."""
    if q is None:
        return list(args)
    out = list(args)
    for i, a in enumerate(out[:-1]):
        if a in ("-cq", "-crf", "-global_quality", "-qp"):
            out[i + 1] = str(q)
    return out


def sound_outputs(track: int, label: str | None, src_ref: str, st: dict, sound: str, container: str,
                  tag: str, loudness: str = "off") -> tuple[list[str], list[dict]]:
    """The output audio streams of one kept track for a sound profile. label: the filter label of the track
    after mutes (None = untouched so far). Returns (filter statements, [{"map", "codec": [name, bitrate|None]}]).
    The downmix happens here, after the mutes, so mutes are made on the full surround track. loudness: see
    loudness.py; anything but "off" re-encodes every track, also with the profile "original"."""
    ch = int(st.get("channels") or 2)
    codec = st.get("codec_name")
    want = {"5.1": ["5.1"], "stereo": ["stereo"], "both": ["stereo", "5.1"]}.get(sound, [])   # the first is the default track
    if ch <= 2:
        want = ["as-is"]
    elif ch <= 6:
        want = ["as-is" if x == "5.1" else x for x in want]
    want = list(dict.fromkeys(want)) or ["as-is"]
    if loudness != "off":
        return _loud_outputs(label or src_ref, st, want, sound, container, tag, loudness)
    stmts: list[str] = []
    outs: list[dict] = []
    src = label or src_ref
    need_filter = [x for x in want if x != "as-is"]
    taps = [src]
    uses = len(want) if (label or need_filter) else 0
    if label and len(want) > 1 or (not label and len(need_filter) > 1):
        n = len(want) if label else len(need_filter)
        taps = [f"[{tag}t{k}]" for k in range(n)]
        stmts.append(f"{src}asplit={n}" + "".join(taps))
    k = 0
    for x in want:
        if x == "as-is":
            if label:   # already re-encoded because of mutes: keep its layout
                enc = (["ac3", "640k"] if ch > 2 and container != ".mp4" else ["aac", f"{max(192, 64 * ch)}k"])
                outs.append({"map": taps[k], "codec": enc, "title": "5.1" if ch > 2 else None})
                k += 1
            else:
                outs.append({"map": src_ref.strip("[]"), "codec": ["copy", None], "title": None})
            continue
        lab = f"[{tag}o{len(outs)}]"
        tap = taps[k] if len(taps) > 1 else src
        k += 1
        stmts.append(f"{tap}{STEREO_MIX if x == 'stereo' else 'aformat=channel_layouts=' + x}{lab}")
        outs.append({"map": lab, "codec": ["ac3", "640k"] if x == "5.1" and container != ".mp4"
                     else ["aac", "384k" if x == "5.1" else "192k"], "title": "Stereo" if x == "stereo" else "5.1"})
    return stmts, outs


def _loud_outputs(src: str, st: dict, want: list[str], sound: str, container: str, tag: str,
                  loudness: str) -> tuple[list[str], list[dict]]:
    """sound_outputs with a loudness setting: `want` are the output tracks ("stereo", "5.1", "as-is")."""
    ch = int(st.get("channels") or 2)
    lay = media.layout_of(st)
    # a layout with a centre we cannot split by name can still be converted to 5.1 for the mixes
    centred = lay["centre"] is not None and (bool(lay["ffmpeg_layout"]) or want != ["as-is"])
    bus = lay["ffmpeg_layout"] if want == ["as-is"] else "5.1(side)"
    outs: list[dict] = []
    ends: list[str] = []      # what each track still needs after the levels
    for k, x in enumerate(want):
        if sound == "original":
            enc = _audio_encoder(st.get("codec_name"), container, None, ch)
            codec, title = [enc[1], enc[3]], None
        elif x == "stereo":
            codec, title = ["aac", "192k"], "Stereo"
        elif ch > 2:
            codec, title = (["ac3", "640k"] if container != ".mp4" else ["aac", "384k"]), "5.1"
        else:
            codec, title = ["aac", "192k"], None
        outs.append({"map": f"[{tag}o{k}]", "codec": codec, "title": title})
        ends.append("aformat=channel_layouts=5.1" if codec[0] == "aac" and x != "stereo" and centred
                    and bus == "5.1(side)" else "")
    if centred:
        labs = [f"[{tag}e{k}]" if end else o["map"] for k, (o, end) in enumerate(zip(outs, ends))]
        stmts = loud_mod.surround(src, [("stereo" if x == "stereo" else "surround", lab) for x, lab in zip(want, labs)],
                                  media.CHANNELS[bus].split(), bus, loudness, tag)
        return stmts + [f"{lab}{end}{o['map']}" for lab, end, o in zip(labs, ends, outs) if end], outs
    # no dialogue channel to work with: the levels of the finished mix
    taps = [src] if len(want) == 1 else [f"[{tag}t{k}]" for k in range(len(want))]
    stmts = [] if len(want) == 1 else [f"{src}asplit={len(want)}" + "".join(taps)]
    for x, tap, o in zip(want, taps, outs):
        mix = {"stereo": STEREO_MIX.rsplit(",", 1)[0] + ",", "5.1": "aformat=channel_layouts=5.1,"}.get(x, "")
        stmts.append(f"{tap}{mix}{loud_mod.whole(loudness)}{o['map']}")
    return stmts, outs


def _mute_expr(mutes: list[dict]) -> str:
    """ffmpeg time expression that is true inside any of the spans ("" for none). Written as a balanced tree,
    ((a+b)+(c+d)): newer ffmpeg builds refuse an expression nested deeper than about 100 levels ("Cannot
    allocate memory"), and a plain a+b+c+... nests one level per term, so a film with more than about 100
    mutes could not be rendered. Every place that joins spans into one expression uses this."""
    terms = [f"between(t,{float(s['start']):.3f},{float(s['end']):.3f})" for s in mutes]
    while len(terms) > 1:
        terms = [f"({terms[i]}+{terms[i + 1]})" if i + 1 < len(terms) else terms[i] for i in range(0, len(terms), 2)]
    return terms[0] if terms else ""


# "centre" (default): on surround tracks silence the dialogue channel only, see mute_graph (stereo tracks are
# always fully muted); "all": silence every channel
DEFAULT_MUTE_MODE = "centre"


def duck_db() -> float:
    """How far (dB) the non-dialogue channels are turned down during a dialogue-channel mute. Default 0:
    they play on untouched (shouted words get every channel silenced instead, see centre.loud_db; turning
    the other channels down on every mute sounded abrupt). CLEANFILTER_DUCK_DB sets it."""
    try:
        return max(0.0, float(os.environ.get("CLEANFILTER_DUCK_DB", "0")))
    except ValueError:
        return 0.0


def mute_graph(src: str, dst: str, expr: str, lay: dict | None = None, others_expr: str | None = None,
               tag: str = "mg") -> list[str]:
    """Filter statements that silence `expr` (a ffmpeg time expression) on the audio stream `src`.

    Full mute (lay=None, or a track with no centre channel): every channel goes to zero.
    Centre-aware (lay = media.layout_of(...) of a surround stream): the centre channel, where the
    dialogue is, is zeroed over `expr`; the other channels (music, effects, ambience, LFE) are turned down
    by duck_db() (default: not at all) over `expr` and zeroed over `others_expr` (the spans where they carry the word too, see
    centre.plan)."""
    if not lay or lay.get("centre") is None or not lay.get("ffmpeg_layout"):
        return [f"{src}volume=enable='{expr}':volume=0{dst}"]
    n, c, name = lay["channels"], lay["centre"], lay["ffmpeg_layout"]
    outs = [f"[{tag}k{k}]" for k in range(n)]
    stmts = [f"{src}channelsplit=channel_layout={name}" + "".join(outs)]
    joined = []
    duck = duck_db()
    gain = f"{10 ** (-duck / 20):.4f}"
    for k in range(n):
        if k == c:
            stmts.append(f"{outs[k]}volume=enable='{expr}':volume=0[{tag}m{k}]")
            joined.append(f"[{tag}m{k}]")
            continue
        chain = []
        if duck > 0:
            chain.append(f"volume=enable='{expr}':volume={gain}")
        if others_expr:
            chain.append(f"volume=enable='{others_expr}':volume=0")
        if chain:
            stmts.append(f"{outs[k]}" + ",".join(chain) + f"[{tag}m{k}]")
            joined.append(f"[{tag}m{k}]")
        else:
            joined.append(outs[k])
    names = media.CHANNELS[name].split()
    stmts.append("".join(joined) + f"join=inputs={n}:channel_layout={name}:map="
                 + "|".join(f"{k}.0-{names[k]}" for k in range(n)) + dst)
    return stmts


def plan_others(video: Path, info: dict, mutes: list[dict], mute_mode: str, forced: list[dict],
                threshold_db: float = -12.0, dry_run: bool = False, log=sys.stderr,
                memo: dict | None = None, only=None, readers: dict | None = None,
                auto: list[dict] | None = None, auto_stream: int | None = None) -> tuple[dict[int, list[dict]], dict]:
    """For centre-aware muting: per audio stream, the spans in which the non-centre channels are
    silenced too (see centre.plan). Returns ({stream: spans}, {stream: notes}); empty for mode 'all'.
    `auto` are the decisions stored in the review for track `auto_stream` (muteplan.auto_spans); on another
    track only its every-channel ones count, and the rest is decided from that track's own audio."""
    others: dict[int, list[dict]] = {}
    notes: dict = {}
    if not mutes or mute_mode != "centre":
        return others, notes
    from . import centre as centre_mod
    for ai, st_ in enumerate(x for x in info["streams"] if x["codec_type"] == "audio"):
        if only is not None and ai not in ((only,) if isinstance(only, int) else only):
            continue
        lay = media.layout_of(st_)
        if lay["centre"] is None or not lay["ffmpeg_layout"]:
            notes[ai] = "full mute (no centre channel)"
            continue
        decided = forced + [x for x in auto or [] if ai == auto_stream or not x.get("centre_only")]
        if dry_run:
            others[ai] = [f for f in decided if not f.get("centre_only")]
            notes[ai] = "centre-aware (plan skipped in a dry run)"
            continue
        print(f"[centre] audio stream {ai} ({lay['layout']}): checking {len(mutes)} mutes", file=log, flush=True)
        pl = centre_mod.plan(video, ai, mutes, lay=lay, threshold_db=threshold_db, forced=decided, log=log,
                             memo=memo, reader=(readers or {}).get(ai))
        others[ai] = pl["others"]
        notes[ai] = {k: v for k, v in pl.items() if k not in ("others", "windows")}
        print(f"[centre] stream {ai}: {len(pl['others'])} of {len(mutes)} mutes also silence the "
              f"other channels ({pl['forced']} already set in the review, {pl['loud']} more shouted, "
              f"{pl['heard']} more heard there)", file=log, flush=True)
    return others, notes


def forced_spans(segs: list[dict]) -> list[dict]:
    """The reviewer's per-segment choice for surround tracks: mute_all true = silence every channel,
    mute_all false = the dialogue channel only (marked centre_only), absent = automatic."""
    out = []
    for s in segs:
        if s.get("action") != "mute" or s.get("mute_all") is None:
            continue
        d = {"start": float(s["start"]), "end": float(s["end"])}
        if not s["mute_all"]:
            d["centre_only"] = True
        out.append(d)
    return out


def parse_preview_mutes(spec: str | None, limit: int = 200) -> list[dict]:
    """Parse the preview's mute list: "start-end" items joined by commas (movie seconds); a trailing
    "-a" marks a span that silences every channel even in centre mode, "-c" one that silences the dialogue
    channel only whatever the plan says."""
    out: list[dict] = []
    for item in (spec or "").split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split("-")
        try:
            a, b = float(parts[0]), float(parts[1])
        except (IndexError, ValueError):
            raise ValueError(f"bad mute span {item!r}")
        if not (math.isfinite(a) and math.isfinite(b)) or b <= a or a < 0:
            raise ValueError(f"bad mute span {item!r}")
        flag = parts[2] if len(parts) > 2 else ""
        out.append({"start": a, "end": b, "action": "mute",
                    "mute_all": True if flag == "a" else False if flag == "c" else None})
        if len(out) > limit:
            raise ValueError("too many mute spans")
    return out


def preview_audio_filter(video: Path, stream: int, clip_start: float, clip_dur: float, spans: list[dict],
                         mute_mode: str = DEFAULT_MUTE_MODE, log=sys.stderr, pre: float = 0.0) -> tuple[str, dict]:
    """The renderer's mute graph for one preview window, as a ffmpeg -filter_complex string that reads
    input 1 (the source file, opened `pre` seconds before the window) audio stream `stream` and ends in a stereo [a] output. Spans are in movie
    time; the window starts at `clip_start`. Returns (graph, notes). Mirrors render(): the spans are
    merged like the render does, a centre-aware mute silences the centre channel and the other channels
    where the span says so (the review screen sends the choice it shows). A span without a choice gets
    `centre.plan`'s, without the transcription, which is too slow for a preview."""
    mutes = merge([dict(s) for s in spans if s["end"] > clip_start and s["start"] < clip_start + clip_dur], gap=0.0)
    forced = forced_spans(spans)
    notes: dict = {"mutes": len(mutes), "mode": mute_mode}
    trim = [f"[1:a:{stream}]atrim=start={pre:.3f},asetpts=PTS-STARTPTS[pv_in]"]  # input 1 starts `pre` s early
    src = "[pv_in]"
    if not mutes:
        return ";".join(trim + [f"{src}aresample=48000,aformat=channel_layouts=stereo[a]"]), notes
    info = media.probe(video)
    st_ = [x for x in info["streams"] if x["codec_type"] == "audio"][stream]
    lay = media.layout_of(st_)
    use = lay if (mute_mode == "centre" and lay["centre"] is not None and lay["ffmpeg_layout"]) else None
    shift = lambda m: {"start": max(0.0, m["start"] - clip_start), "end": m["end"] - clip_start}
    oe = None
    if use:
        from . import centre as centre_mod
        pl = centre_mod.plan(video, stream, mutes, lay=use, transcribe=False, forced=forced, log=log)
        notes["centre"] = {k: v for k, v in pl.items() if k not in ("others", "windows")}
        if pl["others"]:
            oe = _mute_expr([shift(o) for o in pl["others"]])
    expr = _mute_expr([shift(m) for m in mutes])
    stmts = trim + mute_graph(src, "[m]", expr, use, oe, "pv")
    stmts.append("[m]aresample=48000,aformat=channel_layouts=stereo[a]")
    return ";".join(stmts), notes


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


def _esc_path(p: str | Path) -> str:
    """A file path as a filter option value (forward slashes, ':' escaped, single-quoted)."""
    s = str(p).replace("\\", "/").replace("'", "")
    return "'" + s.replace(":", "\\:") + "'"


FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",          # Debian/Ubuntu (fonts-dejavu-core)
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
)


def card_font() -> str | None:
    import os
    env = os.environ.get("CLEANFILTER_CARD_FONT")
    for c in ([env] if env else []) + list(FONT_CANDIDATES):
        if c and Path(c).is_file():
            return c
    return None


def card_text_colour(transfer: str | None) -> str:
    """Card text grey: about SDR reference white (~200 nits) on HDR, off-white on SDR.
    PQ code 0.58 ~ 203 nits; HLG 0.75 ~ reference white."""
    if transfer == "smpte2084":
        return "0x949494"
    if transfer == "arib-std-b67":
        return "0xBFBFBF"
    return "0xE6E6E6"


def card_filter(cut: cutplan.Cut, vs: dict, fps: str, card_dir: Path, k: int) -> str:
    """Video chain (a source) for one bridge card: black, the title and wrapped summary centred
    in the source's size / pixel format / colour signalling, fading in and out."""
    w, h = int(vs["width"]), int(vs["height"])
    sar = str(vs.get("sample_aspect_ratio") or "1:1").replace(":", "/")
    if sar in ("0/1", "N/A", "0/0"):
        sar = "1/1"
    pix = vs.get("pix_fmt") or "yuv420p"
    nfr = cut.card_frames or max(1, int(round(cut.card_s * float(cutplan.parse_fps(fps) or 24))))
    dur = nfr / (cutplan.parse_fps(fps) or 24)
    # size text to the picture area inside letterbox bars: base it on the smaller of h and w*9/16
    ref = min(h, w * 9 / 16)
    t_size, b_size = int(ref * 0.070), int(ref * 0.056)
    lines = [(cut.title, t_size)] + [(ln, b_size) for ln in cutplan.wrap_lines(cut.body, 38)]
    heights = [int(sz * 1.45) for _, sz in lines]
    heights[0] += int(b_size * 0.6)  # gap under the title
    y = (h - sum(heights)) // 2
    font = card_font()
    colour = card_text_colour(vs.get("color_transfer"))
    chain = [f"color=c=black:s={w}x{h}:r={fps}", f"trim=end_frame={nfr}", f"format={pix}", f"setsar={sar}"]
    for i, ((text, size), lh) in enumerate(zip(lines, heights)):
        tf = card_dir / f"card{k}_{i}.txt"
        tf.write_text(text, encoding="utf-8")
        opt = [f"textfile={_esc_path(tf)}", "expansion=none", f"fontsize={size}", f"fontcolor={colour}",
               "x=(w-text_w)/2", f"y={y}"]
        if font:
            opt.insert(0, f"fontfile={_esc_path(font)}")
        chain.append("drawtext=" + ":".join(opt))
        y += lh
    f = min(cutplan.CARD_FADE_S, dur / 3)
    chain += [f"fade=t=in:st=0:d={f:.3f}", f"fade=t=out:st={dur - f:.3f}:d={f:.3f}"]
    params = []
    for key, val in (("color_primaries", vs.get("color_primaries")), ("color_trc", vs.get("color_transfer")),
                     ("colorspace", vs.get("color_space")), ("range", vs.get("color_range"))):
        if val and val not in ("unknown", "reserved"):
            params.append(f"{key}={val}")
    if params:
        chain.append("setparams=" + ":".join(params))
    return ",".join(chain)


def build(video: Path, tmp_video: Path, mutes: list[dict], cuts: list, blur: bool, *,
          enc: dict, bleep: bool = False, bleep_freq: int = 1000, bleep_level: float = 0.25,
          container: str = ".mkv", card_dir: Path | None = None, hard_cuts: bool = False,
          blur_plan: BlurPlan | None = None, blur_method: str = "gaussian", blur_strength: float = 1.0,
          blur_margin: float = 0.15, mute_mode: str = "all",
          others: dict[int, list[dict]] | None = None, audio_streams: list[int] | None = None,
          audio_langs: dict[int, str | None] | None = None, blanks: list[dict] | None = None,
          picture: str = "original", sound: str = "original", loudness: str = "off", gpu: dict | None = None,
          picture_from: dict | None = None) -> tuple[list[str], dict, dict]:
    """Build the main ffmpeg command. Returns (cmd, notes, pipe_info).

    picture_from: {"path", "offset"} of a clean copy whose picture is already what this render would encode
    (reuse.find): its video stream is copied and only the sound is made. When the picture is encoded, notes
    has "made_with": the video filter statements and encoder arguments, for reuse.picture_key.

    cuts: cutplan.Cut list (planned, snapped, quantised) - or plain {"start","end"} dicts, which
    are treated as plain cuts. hard_cuts=True reproduces the old hard splice (no fades/cards)."""
    info = media.probe(video)
    vs = [s for s in info["streams"] if s["codec_type"] == "video"
          and not s.get("disposition", {}).get("attached_pic")][0]
    astreams_all = [s for s in info["streams"] if s["codec_type"] == "audio"]
    # audio_streams: which input audio streams the output keeps, in output order (default: all)
    sel = list(audio_streams) if audio_streams is not None else list(range(len(astreams_all)))
    astreams = [astreams_all[i] for i in sel]
    dur = float(info["format"].get("duration") or media.duration(video))
    fps = vs.get("avg_frame_rate") if cutplan.parse_fps(vs.get("avg_frame_rate")) else vs.get("r_frame_rate")
    if not cutplan.parse_fps(fps):
        fps = "24"
    cuts = [c if isinstance(c, cutplan.Cut) else cutplan.Cut(float(c["start"]), float(c["end"]), "plain")
            for c in cuts]
    if hard_cuts:
        for c in cuts:
            c.treatment = "plain"
    na = len(astreams)
    mute_needed = bool(mutes) and na > 0
    expr = _mute_expr(mutes) if mutes else None
    # per audio stream: centre-aware layout info (None = silence every channel) and the spans in
    # which the other channels are silenced too
    lays: dict[int, dict | None] = {}
    oexprs: dict[int, str | None] = {}
    for ai, st_ in enumerate(astreams):
        li = media.layout_of(st_)
        lays[ai] = li if (mute_mode == "centre" and li["centre"] is not None) else None
        oexprs[ai] = _mute_expr(others[sel[ai]]) if others and others.get(sel[ai]) else None
    notes: dict = {}
    pipe: dict = {}
    blanks = [dict(b) for b in (blanks or [])]
    pic = picture_plan(vs, picture)
    reencode_video = bool(cuts or blur or blanks or pic["reencode"])
    # the picture profile on the graphics card: only when nothing before it needs ordinary frames at the
    # source size (spliced cuts with cards, the blur overlay)
    gpu_pic = gpu_picture(pic, gpu) if (gpu and pic["reencode"] and not cuts and not blur) else None

    # spliced cuts put cards of the source's size between the parts, so there the profile comes last
    pic_first = bool(blur and pic["reencode"] and pic["filters"] and not cuts)

    cmd = ["ffmpeg", "-hide_banner", "-v", "error", "-stats", "-y"]
    fc: list[str] = []
    vfc: list[str] = []   # the statements that make the picture

    def vid(stmt: str) -> None:
        vfc.append(stmt)
        if not picture_from:
            fc.append(stmt)

    if blur:
        # input 0: the original (decoded, blurred and encoded by ffmpeg itself, so bit depth,
        # colour tags and HDR side data are kept as on the cut-only route); input 1: a small
        # greyscale mask per frame from blur.mask_frame (every frame of the original timeline)
        w, h = int(vs["width"]), int(vs["height"])
        mw, mh = blur_mod.mask_size(w, h)
        cmd += encoders.input_args(enc) if not picture_from else []
        cmd += ["-i", str(video)]
        if not picture_from:
            cmd += ["-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{mw}x{mh}", "-r", fps, "-i", "-"]
        ain = "0"
        start = float(vs.get("start_time") or 0.0)
        pix = vs.get("pix_fmt") or "yuv420p"
        base = "[0:v:0]"
        if pic_first:
            # smaller and converted before the blur: every frame of the film goes through the blur's filters, so on
            # a 4K HDR film this is twice as fast (8.7 against 18.5 frames a second on a Xeon E5-2620 v4 pair)
            w, h = pic["size"] or (w, h)
            pix = "yuv420p" if pic["tonemap"] else pix
            base += ",".join(pic["filters"]) + ","
        afmt, ofmt = _ALPHA_FMT.get(pix, ("yuva444p", "auto"))
        depth = 10 if "10" in pix else 12 if "12" in pix else 8
        gray = {8: "gray", 10: "gray10le", 12: "gray12le"}[depth]
        segs = (blur_plan.segs if blur_plan is not None else [])
        chain = ",".join(blur_mod.segment_filter(sg, w, h, blur_method, blur_strength, blur_margin) for sg in segs) or "null"
        en = _mute_expr(segs) or "0"
        vid(f"{base}split[vbase][vbl0]")
        vid(f"[vbl0]{chain},format={afmt}[vbl1]")
        vid(f"[1:v]setpts=PTS+{start:.6f}/TB,scale={w}:{h}:flags=bilinear,format={gray}[vmask]")
        vid("[vbl1][vmask]alphamerge[vbla]")
        vid(f"[vbase][vbla]overlay=format={ofmt}:eof_action=pass:enable='{en}'[vblur]")
        vin = "vblur"
        pipe = {"width": w, "height": h, "fps": fps, "mask_w": mw, "mask_h": mh, "start": start, "dur": dur}
        notes["video"] = f"re-encode (region blur{', cuts' if cuts else ''}) with {enc['encoder']}"
    else:
        if not picture_from:
            cmd += encoders.input_args(enc) if reencode_video else []
            cmd += gpu_pic[0] if gpu_pic else []
        cmd += ["-i", str(video)]
        vin, ain = "0:v:0", "0"
        why = [x for x in ("frame-accurate cuts" if cuts else "", "blanked scenes" if blanks else "",
                           pic["note"] if pic["reencode"] else "") if x]
        notes["video"] = f"re-encode ({', '.join(why)}) with {enc['encoder']}" if reencode_video else "copy"

    sine_idx = None
    if bleep and mute_needed:
        sine_idx = 2 if blur and not picture_from else 1
        cmd += ["-f", "lavfi", "-i", f"sine=frequency={bleep_freq}:sample_rate=48000"]
    if picture_from:
        old_idx = 1 if sine_idx is None else sine_idx + 1
        cmd += ["-itsoffset", f"{picture_from['offset']:.6f}", "-i", str(picture_from["path"])]

    a_out: list[str] = []
    if cuts:
        if hard_cuts:
            items = [cutplan.Item("piece", a, b) for a, b in cutplan.kept_pieces(cuts, dur)]
            if not items:
                raise SystemExit("Skip ranges cover the whole video")
        else:
            try:
                items = cutplan.timeline(cuts, dur)
            except ValueError:
                raise SystemExit("Skip ranges cover the whole video")
        pieces = [it for it in items if it.kind == "piece"]
        n = len(pieces)
        fr = cutplan.parse_fps(fps)
        half = 0.5 / fr if fr else 0.0
        # ---- video: trim each kept piece (frame-grid midpoints so each piece has exactly
        # round((b - a) * fps) frames), fade, and generate the cards
        if n > 1:
            vid(f"[{vin}]split={n}" + "".join(f"[vs{i}]" for i in range(n)))
        vlabels: list[str] = []
        pi = ci = 0
        for it in items:
            if it.kind == "piece":
                src = f"[vs{pi}]" if n > 1 else f"[{vin}]"
                # trim (generous, for an early end of stream) + select (exact, pts-based): some
                # ffmpeg builds drop a frame in trim when pts + duration passes the end, and only
                # some inputs (the blur pipe) carry frame durations
                first, last = it.start <= 0, it.end >= dur - 1e-3
                a = it.start - half
                b = it.end - half
                chain = f"{src}trim=start={0.0 if first else max(0.0, a - 2 * half):.6f}"
                chain += f":end={dur + 1.0 if last else b + 4 * half:.6f}"
                conds = ([] if first else [f"gte(t,{a:.6f})"]) + ([] if last else [f"lt(t,{b:.6f})"])
                if conds:
                    chain += ",select='" + "*".join(conds) + "'"
                chain += ",setpts=PTS-STARTPTS"
                if it.fade_in:
                    chain += f",fade=t=in:st=0:d={it.fade_in:.3f}"
                if it.fade_out:
                    chain += f",fade=t=out:st={it.length - it.fade_out:.3f}:d={it.fade_out:.3f}"
                vid(chain + f"[v{pi}]")
                vlabels.append(f"[v{pi}]")
                pi += 1
            else:
                vid(card_filter(it.cut, vs, fps, card_dir or Path(tempfile.gettempdir()), ci) + f"[c{ci}]")
                vlabels.append(f"[c{ci}]")
                ci += 1
        if len(vlabels) > 1:
            # fps: the joined stream carries no frame rate, and an encoder without one starves the
            # picture (a 4K film came out at 1.3 Mbit/s)
            vid("".join(vlabels) + f"concat=n={len(vlabels)}:v=1:a=0,fps={fps}[vout]")
        else:
            vid(f"{vlabels[0]}null[vout]")
        # ---- audio, per stream: trim (reaching XFADE/2 into the cut at plain joins), mutes on
        # the original timeline, fades; then join: crossfade at plain joins, silence for cards
        for ai in range(na):
            st = astreams[ai]
            sr = int(st.get("sample_rate") or 48000)
            layout = st.get("channel_layout") or f"{int(st.get('channels') or 2)}c"
            if n > 1:
                fc.append(f"[{ain}:a:{sel[ai]}]asplit={n}" + "".join(f"[as{ai}_{i}]" for i in range(n)))
            labels: list[tuple[str, cutplan.Item]] = []
            pi = ci = 0
            for it in items:
                if it.kind == "piece":
                    src = f"[as{ai}_{pi}]" if n > 1 else f"[{ain}:a:{sel[ai]}]"
                    a0 = it.start - it.a_ext_start
                    b0 = it.end + it.a_ext_end
                    end_opt = f":end={b0:.6f}" if it.end < dur - 1e-3 else ""
                    chain = f"{src}atrim=start={a0:.6f}{end_opt},asetpts=PTS-STARTPTS"
                    if mute_needed and lays[ai]:
                        fc.append(chain + f",asetpts=PTS+{a0:.6f}/TB[mi{ai}_{pi}]")
                        fc.extend(mute_graph(f"[mi{ai}_{pi}]", f"[mo{ai}_{pi}]", expr, lays[ai], oexprs[ai],
                                             f"mg{ai}_{pi}"))
                        chain = f"[mo{ai}_{pi}]asetpts=PTS-STARTPTS"
                    elif mute_needed:
                        chain += (f",asetpts=PTS+{a0:.6f}/TB,volume=enable='{expr}':volume=0,"
                                  f"asetpts=PTS-STARTPTS")
                    if it.afade_in:
                        chain += f",afade=t=in:st={it.a_ext_start:.6f}:d={it.afade_in:.3f}"
                    if it.afade_out:
                        chain += f",afade=t=out:st={it.length + it.a_ext_start - it.afade_out:.6f}:d={it.afade_out:.3f}"
                    lab = f"[p{ai}_{pi}]"
                    pi += 1
                else:
                    nsamp = int(round(it.cut.card_frames / fr * sr)) if (fr and it.cut.card_frames) else int(round(it.card_s * sr))
                    lab = f"[ac{ai}_{ci}]"
                    fc.append(f"anullsrc=channel_layout={layout}:sample_rate={sr},atrim=end_sample={nsamp}{lab}")
                    ci += 1
                    labels.append((lab, it))
                    continue
                fc.append(chain + lab)
                labels.append((lab, it))
            cur, cur_it = labels[0]
            for j, (lab, it) in enumerate(labels[1:], 1):
                out = f"[j{ai}_{j}]"
                if cur_it.kind == "piece" and it.kind == "piece" and cur_it.xfade_next > 0:
                    fc.append(f"{cur}{lab}acrossfade=d={cur_it.xfade_next:.6f}:c1=tri:c2=tri{out}")
                else:
                    fc.append(f"{cur}{lab}concat=n=2:v=0:a=1{out}")
                cur, cur_it = out, it
            fc.append(f"{cur}anull[am{ai}]")
        a_out = [f"[am{ai}]" for ai in range(na)]
        notes["audio"] = "re-encode" if na else "none"
        notes["kept_ranges"] = [(round(p.start, 3), round(p.end, 3)) for p in pieces]
        notes["cards"] = sum(1 for it in items if it.kind == "card")
        notes["expected_duration"] = round(cutplan.output_duration(items), 3)
    elif mute_needed:
        for ai in range(na):
            fc.extend(mute_graph(f"[{ain}:a:{sel[ai]}]", f"[am{ai}]", expr, lays[ai], oexprs[ai], f"mg{ai}"))
        a_out = [f"[am{ai}]" for ai in range(na)]
        notes["audio"] = "re-encode (mutes)"
    if mute_needed:
        notes["mute_mode"] = {str(sel[ai]): ("centre-aware" if lays[ai] else "all channels") for ai in range(na)}
    else:
        notes["audio"] = "copy" if na else "none"

    if sine_idx is not None:
        # the tone is laid on the OUTPUT timeline: mutes mapped through the cuts and cards
        out_mutes = cutplan.map_ranges(mutes, cuts) if cuts else mutes
        oexpr = _mute_expr(out_mutes) if out_mutes else "0"
        fc.append((f"[{sine_idx}:a]asplit={na}" + "".join(f"[bs{ai}]" for ai in range(na))) if na > 1
                  else f"[{sine_idx}:a]anull[bs0]")
        outs = []
        for ai in range(na):
            tone = f"[bs{ai}]volume=enable='{oexpr}':volume={bleep_level},volume=enable='not({oexpr})':volume=0"
            fc.append(tone + f"[bl{ai}]")
            fc.append(f"{a_out[ai]}[bl{ai}]amix=inputs=2:duration=first:normalize=0[ab{ai}]")
            outs.append(f"[ab{ai}]")
        a_out = outs
        notes["bleep"] = True

    # ---- the picture after cuts and blur: blanked scenes, the picture profile, the encoder's own filters
    post: list[str] = list(gpu_pic[1]) if gpu_pic else []
    if gpu_pic:
        notes["video"] += " (decode, scale and tone-map on the GPU)"
    if blanks:
        bl = cutplan.map_ranges(blanks, cuts) if cuts else blanks
        en = _mute_expr(bl)
        if en:
            post.append(f"drawbox=x=0:y=0:w=iw:h=ih:color=black:t=fill:enable='{en}'")
            font = card_font()
            if font:
                tf = (card_dir or Path(tempfile.gettempdir())) / "blank.txt"
                tf.write_text("Scene removed", encoding="utf-8")
                post.append(f"drawtext=fontfile={_esc_path(font)}:textfile={_esc_path(tf)}:expansion=none:"
                            f"fontsize=h/26:fontcolor={card_text_colour(vs.get('color_transfer'))}:"
                            f"x=(w-text_w)/2:y=(h-text_h)/2:enable='{en}'")
        notes["blanked"] = [(round(float(b["start"]), 3), round(float(b["end"]), 3)) for b in blanks]
    if reencode_video:
        post += ([] if gpu_pic or pic_first else pic["filters"]) + list(enc["pre_filters"])
    if post:
        src = "[vout]" if cuts else f"[{vin}]"
        vid(src + ",".join(post) + "[vfin]")
        vmap = "[vfin]"
    else:
        vmap = "[vout]" if cuts else (f"[{vin}]" if blur else vin)
    notes["picture"] = picture
    if reencode_video:
        cards = _esc_path(card_dir or Path(tempfile.gettempdir()))[:-1]   # a new temporary folder each time
        notes["made_with"] = {"filters": [x.replace(cards, "'CARDS") for x in vfc] + (gpu_pic[0] if gpu_pic else []),
                              "encoder": [enc["encoder"], *_with_quality(enc["args"], pic["quality"]), *pic["tags"]],
                              "fps": fps}
    if picture_from:
        notes["video"] = "copied from the existing clean copy (nothing in the picture changed)"
        vmap = f"{old_idx}:v:0"

    # ---- sound profile and loudness: made after the mutes, one or two output tracks per kept track
    aouts: list[dict] | None = None
    if na and (sound in SOUNDS and sound != "original" or loudness != "off"):
        aouts = []
        for ai in range(na):
            stmts, outs = sound_outputs(sel[ai], a_out[ai] if a_out else None, f"[{ain}:a:{sel[ai]}]", astreams[ai],
                                        sound, container, f"sp{ai}", loudness)
            fc.extend(stmts)
            for o in outs:
                aouts.append({**o, "track": sel[ai]})
        notes["sound"] = sound
        if loudness != "off":
            notes["loudness"] = loudness
        if any(o["codec"][0] != "copy" for o in aouts):
            notes["audio"] = "re-encode" + (" (mutes)" if mute_needed and not cuts else "")

    if fc:
        cmd += media.filter_complex_args(";".join(fc))
    cmd += ["-map", vmap]
    if na and aouts is not None:
        for o in aouts:
            cmd += ["-map", o["map"]]
    elif na:
        if a_out:
            for lab in a_out:
                cmd += ["-map", lab]
        else:
            for i in sel:
                cmd += ["-map", f"{ain}:a:{i}"]
    cmd += ["-map_metadata", f"{ain}"]
    out_tracks = [o["track"] for o in aouts] if aouts is not None else list(sel)
    for j, i in enumerate(out_tracks):
        lang = media.iso639_2((audio_langs or {}).get(i))
        if lang:
            cmd += [f"-metadata:s:a:{j}", f"language={lang}"]
        cmd += [f"-disposition:a:{j}", "default" if j == 0 else "0"]
        if aouts is not None and aouts[j].get("title"):
            cmd += [f"-metadata:s:a:{j}", f"title={aouts[j]['title']}"]
    if picture_from:
        cmd += ["-c:v", "copy", "-map_chapters", "-1" if cuts else ain]
    elif reencode_video:
        cmd += ["-c:v", enc["encoder"], *_with_quality(enc["args"], pic["quality"]), *pic["tags"]]
        cmd += ["-map_chapters", "-1" if cuts else ain]
    else:
        cmd += ["-c:v", "copy"]
        cmd += ["-map_chapters", ain]
    if na and aouts is not None:
        for j, o in enumerate(aouts):
            cmd += [f"-c:a:{j}", o["codec"][0]] + ([f"-b:a:{j}", o["codec"][1]] if o["codec"][1] else [])
    elif na and a_out:
        for j, st_ in enumerate(astreams):
            cmd += _audio_encoder(st_.get("codec_name"), container, j, int(st_.get("channels") or 2))
    elif na:
        cmd += ["-c:a", "copy"]
    cmd += ["-f", "matroska" if container == ".mkv" else "mp4", str(tmp_video)]
    return cmd, notes, pipe


def _mask_pipe(proc: subprocess.Popen, plan: BlurPlan, pipe: dict) -> int:
    """Write one blur mask per frame of the original timeline to ffmpeg's stdin."""
    fps = cutplan.parse_fps(pipe["fps"]) or 24.0
    mw, mh, start = pipe["mask_w"], pipe["mask_h"], pipe["start"]
    zero = bytes(mw * mh)
    n_frames = int(math.ceil(pipe["dur"] * fps)) + int(math.ceil(2 * fps))  # a little extra; ffmpeg stops reading
    n = 0
    try:
        for k in range(n_frames):
            m = blur_mod.mask_frame(plan, start + k / fps, mw, mh)
            proc.stdin.write(zero if m is None else m.tobytes())
            n += 1
        proc.stdin.close()
    except (BrokenPipeError, OSError):
        pass  # ffmpeg finished (or failed; its exit code tells)
    return n


def render(video: str | Path, edl: str | Path, out: str | Path | None = None, edition: str = "Clean",
           out_dir: str | None = None, bleep: bool = False, ext: str = ".mkv", force: bool = False,
           dry_run: bool = False, encoder: str = "auto", out_codec: str = "auto",
           blur_method: str = "gaussian", blur_strength: float = 1.0, blur_boxes: str = "interpolate",
           blur_margin: float = 0.15, subtitles: bool = True, sidecar: bool | None = None,
           mask_subs: bool = True, wordlist: str | None = None, tiers: list[str] | None = None, force_unapproved: bool = False,
           hard_cuts: bool = False, snap: bool = True,
           subtitle_style: str | None = None, substitutions: str | None = None,
           mute_mode: str | None = None, centre_threshold_db: float = -12.0,
           keep_other_audio: bool = False, picture: str = "original", sound: str = "original",
           loudness: str = "off", cuts_default: str = "splice", gpu_convert: bool = True, full_encode: bool = False,
           log=sys.stderr) -> dict:
    """Render the clean edition. hard_cuts=True: old-style splices (no snapping, fades or cards).
    snap=False: keep cut edges exactly where the review put them (fades and cards still apply).

    A cut whose treatment is "blank" does not shorten the film: the picture goes black and every channel
    is silent over it, so nothing is spliced. cuts_default: what a cut without a treatment gets, "blank"
    (the app's default) or "splice" (fade to a card or a gentle cut, as cutplan decides).
    picture: "original" (copy when nothing touches the picture), "1080p-sdr", "4k-sdr", "4k-hdr".
    sound: "original", "5.1", "stereo" or "both"; the downmix is made after the mutes.
    loudness: "off", "clearer" or "night" (loudness.py), also after the mutes; it never touches the picture.

    When the output exists already and nothing its picture was made from has changed (see reuse.py), the
    picture is copied from it and only sound and subtitles are made; full_encode=True always encodes. The old
    copy is replaced at the very end, by a finished file."""
    if picture not in PICTURES:
        raise SystemExit(f"Unknown picture profile {picture!r}; choose from {', '.join(PICTURES)}")
    if sound not in SOUNDS:
        raise SystemExit(f"Unknown sound profile {sound!r}; choose from {', '.join(SOUNDS)}")
    if loudness not in loud_mod.LOUDNESS:
        raise SystemExit(f"Unknown loudness {loudness!r}; choose from {', '.join(loud_mod.LOUDNESS)}")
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
    # cuts that blank the picture instead of shortening the film: muted on every channel, black on screen
    blank_segs = [s for s in segs if s["action"] == "skip" and not hard_cuts
                  and (s.get("treatment") == "blank"
                       or (cuts_default == "blank" and s.get("treatment") not in cutplan.TREATMENTS))]
    blanks = merge([{"start": float(s["start"]), "end": float(s["end"]), "action": "skip"} for s in blank_segs], gap=0.0)
    segs = [s for s in segs if not any(s is b for b in blank_segs)]
    mutes = merge([dict(s) for s in segs if s["action"] == "mute"]
                  + [{"start": b["start"], "end": b["end"], "action": "mute"} for b in blanks], gap=0.0)
    forced_all = forced_spans(segs) + [{"start": b["start"], "end": b["end"]} for b in blanks]
    mute_mode = (mute_mode or ((doc or {}).get("audio") or {}).get("mute_mode") or DEFAULT_MUTE_MODE).lower()
    if mute_mode not in ("all", "centre"):
        raise SystemExit("mute mode must be 'all' or 'centre'")
    cut_segs = [s for s in segs if s["action"] == "skip"]
    skips = merge([{"start": s["start"], "end": s["end"], "action": "skip"} for s in cut_segs], gap=0.0)
    blurs = [s for s in segs if s["action"] == "blur"]
    out = Path(out) if out else edition_output_path(video, edition, Path(out_dir) if out_dir else None, ext)
    if out.resolve() == video.resolve():
        raise SystemExit("Refusing to overwrite the source video")
    if out.exists() and not force and not dry_run:
        raise SystemExit(f"Output exists: {out} (use --force to overwrite)")

    source_id = reuse.identity(video)
    info = media.probe(video)
    analysed_lang = ((doc or {}).get("analysis") or {}).get("language") or "en"
    audio_plan = media.plan_audio_tracks(video, analysed_lang, keep_other_audio, log) \
        if any(s_["codec_type"] == "audio" for s_ in info["streams"]) else {"keep": [], "dropped": [], "tracks": []}
    vcodec = next(s["codec_name"] for s in info["streams"] if s["codec_type"] == "video")
    vs_main = next(s for s in info["streams"] if s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic"))
    enc = (encoders.choose(vcodec, encoder, out_codec) if (skips or blurs or blanks or picture_plan(vs_main, picture)["reencode"])
           else {"encoder": "copy", "hw": False, "pre_filters": []})
    if sound != "original" and not keep_other_audio and audio_plan["keep"]:
        audio_plan = {**audio_plan, "keep": audio_plan["keep"][:1]}   # one clean track; the same-language duplicates go

    # ---- plan the cuts: snap edges to shot boundaries / dialogue gaps, treatments, frame grid
    sub_sources = sub_skipped = None
    if subtitles and not dry_run:
        sub_sources, sub_skipped = subs_mod.collect_sources(video)
    cuts: list[cutplan.Cut] = []
    plan_info: dict = {}
    if skips:
        dur = float(info["format"].get("duration") or media.duration(video))
        vs0 = next(s for s in info["streams"] if s["codec_type"] == "video")
        fps = cutplan.parse_fps(vs0.get("avg_frame_rate")) or cutplan.parse_fps(vs0.get("r_frame_rate"))
        speech: list = []
        bounds: list = []
        if snap and not hard_cuts:
            transcript = (doc or {}).get("transcript") or []
            if transcript:
                speech, plan_info["speech_source"] = cutplan.speech_from_cues(transcript), "transcript"
            elif sub_sources:
                full = [x for x in sub_sources if not x.get("forced")] or sub_sources
                best = max(full, key=lambda x: len(x["cues"]))
                speech, plan_info["speech_source"] = cutplan.speech_from_cues(best["cues"]), best["origin"]
            if not dry_run:
                t_snap = time.time()
                edges = sorted({e for s in skips for e in (float(s["start"]), float(s["end"]))})
                bounds = cutplan.probe_all_bounds(str(video), edges,
                                                  threshold=cutplan.scene_threshold(vs0.get("color_transfer")))
                plan_info["shot_probe_s"] = round(time.time() - t_snap, 2)
                plan_info["shot_bounds_found"] = len(bounds)
        cuts = cutplan.plan(cut_segs, dur, bounds, speech, snap=snap and not hard_cuts)
        cuts = cutplan.quantize(cuts, fps, dur)
        if hard_cuts:
            for c in cuts:
                c.treatment = "plain"
        plan_info["cuts"] = [c.as_dict() for c in cuts]
        plan_info["mode"] = "hard" if hard_cuts else "gentle"

    if not dry_run:   # first: the temporary folder must be on the output's disk for the final replace
        out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cleanfilter-", dir=str(out.parent) if out.parent.exists() else None) as td, \
            tempfile.TemporaryDirectory(prefix="cleanfilter-cards-") as card_td:
        tdp = Path(td)
        tmp_video = tdp / f"main{ext}"
        plan = BlurPlan(blurs, mode=blur_boxes, margin=blur_margin) if blurs else None
        auto = []
        if doc is not None and mute_mode == "centre" and mutes and audio_plan["keep"]:
            from . import muteplan
            if not dry_run:
                # decide what the review has no answer for yet, and write it there: the review shows what was done
                new = muteplan.ensure(video, doc, transcribe=True, stream=audio_plan["keep"][0], log=log,
                                      muted_only=True, threshold_db=centre_threshold_db)
                muteplan.record(edl_p, doc, new)
            auto = muteplan.auto_spans(doc["segments"])
        others, centre_notes = plan_others(video, info, mutes, mute_mode, forced_all, centre_threshold_db,
                                           dry_run, log, only=audio_plan["keep"], auto=auto,
                                           auto_stream=audio_plan["keep"][0] if audio_plan["keep"] else None)
        def make(gpu, picture_from=None):
            return build(video, tmp_video, mutes, cuts, bool(blurs), enc=enc, bleep=bleep,
                         container=ext, card_dir=Path(card_td), hard_cuts=hard_cuts,
                         blur_plan=plan, blur_method=blur_method, blur_strength=blur_strength,
                         blur_margin=blur_margin, mute_mode=mute_mode, others=others,
                         audio_streams=audio_plan["keep"],
                         audio_langs={t["index"]: t["language"] for t in audio_plan["tracks"]},
                         blanks=blanks, picture=picture, sound=sound, loudness=loudness, gpu=gpu, picture_from=picture_from)

        if loudness != "off" and audio_plan["keep"]:
            print(f"[sound] loudness: {loud_mod.LABELS[loudness].lower()}, after the mutes"
                  + (". The original soundtrack cannot be copied with this on: every kept track is encoded again in "
                     "its own layout" if sound == "original" else ""), file=log, flush=True)
        gpu = encoders.gpu_convert(enc) if (gpu_convert and enc["encoder"] != "copy") else None
        cmd, notes, pipe = make(gpu)
        made = notes.pop("made_with", None)
        on_gpu = "on the GPU" in str(notes.get("video"))
        notes["audio_tracks"] = {"kept": audio_plan["keep"], "dropped": audio_plan["dropped"],
                                 "languages": {str(t["index"]): t["language"] for t in audio_plan["tracks"]}}
        if centre_notes:
            notes["centre_plan"] = {str(k): v for k, v in centre_notes.items()}
        notes.update(plan_info)
        pretty = "ffmpeg " + " ".join(shlex.quote(c) for c in cmd[1:])
        if dry_run:
            return {"command": pretty, "notes": notes, "output": str(out), "encoder": enc["encoder"]}
        t0 = time.time()
        # ---- the picture: from the existing clean copy when nothing it was made from has changed
        key = None
        reused = False
        if made and ext == ".mkv":
            key = reuse.picture_key(source_id, picture, made["encoder"], made["fps"], cuts, blanks,
                                    {"segments": plan.segs, "boxes": blur_boxes, "margin": blur_margin} if plan else None,
                                    made["filters"])
            if out.exists():
                old, why = (None, "asked for") if full_encode else reuse.find(out, key)
                if old:
                    print("[picture] nothing in the picture changed: copying it from the existing clean copy, only "
                          "sound and subtitles are made", file=log, flush=True)
                    rcmd, rnotes, _ = make(None, old)
                    print("ffmpeg " + " ".join(shlex.quote(c) for c in rcmd[1:]), file=log, flush=True)
                    rc = subprocess.run(rcmd).returncode
                    why = f"ffmpeg failed with code {rc}" if rc else reuse.check(tmp_video, old["video"])
                    reused = not why
                    if reused:
                        rnotes.pop("made_with", None)
                        notes.update(rnotes)
                        pretty = "ffmpeg " + " ".join(shlex.quote(c) for c in rcmd[1:])
                if not reused:
                    print(f"[picture] encoding the picture again: {why}", file=log, flush=True)
                    notes["picture_encoded_because"] = why
        if not reused:
            print(pretty, file=log)
        if reused:
            pass
        elif blurs:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            frames = _mask_pipe(proc, plan, pipe)
            rc = proc.wait()
            if rc != 0:
                raise SystemExit(f"ffmpeg failed with code {rc}")
            notes["mask_frames_written"] = frames
            if any(not s.get("samples") for s in blurs):
                notes["blur_warning"] = "some blur segments had no boxes (e.g. from an .edl); those ranges were fully blurred"
        else:
            rc = subprocess.run(cmd).returncode
            if rc != 0 and on_gpu:
                # the graphics-card route did not run (driver, codec or filter missing): the same on the CPU
                print("[render] the GPU decode / tone-map route failed; converting on the CPU instead (slower)",
                      file=log, flush=True)
                cmd, notes2, pipe = make(None)
                notes.update({k: v for k, v in notes2.items() if k in ("video",)})
                notes["gpu_convert"] = "failed, CPU used"
                pretty = "ffmpeg " + " ".join(shlex.quote(c) for c in cmd[1:])
                print(pretty, file=log)
                rc = subprocess.run(cmd).returncode
            if rc != 0:
                raise SystemExit(f"ffmpeg failed with code {rc}")
        t_main = time.time() - t0
        print(f"[render] picture and sound done in {t_main:.0f}s", file=log, flush=True)
        made_video = None
        if key:
            try:
                made_video = old["video"] if reused else reuse.video_facts(tmp_video)
            except Exception as e:  # noqa: BLE001 - only the next render's shortcut depends on it
                print(f"[picture] cannot read back the new picture ({e}); the next render encodes it again", file=log)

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
            # Cleaning runs on the original timeline: review segments incl. "keep" decide which
            # subtitle words are cleaned. Retiming comes after, with the cuts as removed ranges plus
            # the card time inserted at each (bridge cards add time back).
            sub_segs = doc.get("segments", []) if doc is not None else segs
            # a blanked scene loses its subtitles but not its time
            removed = sorted(cutplan.retime_cuts(cuts) + [{"start": b["start"], "end": b["end"], "insert": b["end"] - b["start"]}
                                                           for b in blanks], key=lambda c: c["start"])
            sources, skipped_subs = subs_mod.process_sources(video, removed, wl, mask_subs,
                                                             segments=sub_segs, style=style, subs_map=smap,
                                                             sources=(sub_sources, sub_skipped),
                                                             transcript=(doc or {}).get("transcript"))
            for src in sources:
                ck = src.get("clock")
                if ck and ck["moved"]:
                    print(f"[subtitles] {src['origin']}: moved onto the film's clock ({ck['start_s']:+.2f} s at the "
                          f"start, {ck['end_s']:+.2f} s at the end)", file=log, flush=True)
            for i, src in enumerate(sources):
                if not src["cues"]:  # an empty track (e.g. a forced track with nothing left) cannot be muxed
                    skipped_subs.append({"origin": src["origin"], "reason": "no cues left after cuts"})
                    continue
                p = tdp / f"sub{i}.srt"
                p.write_text(subs_mod.write_srt(src["cues"]), encoding="utf-8")
                sub_files.append((p, src))
                sub_report.append({"origin": src["origin"], "language": src.get("language"), **src["stats"]})

        # ---- mux subtitles into the container, with language, title and default/forced flags:
        # the full clean track is not default (subtitles stay off unless chosen); the generated
        # forced track is forced + default so players show it when subtitles are off (Plex: "Shown
        # with foreign audio" picks a forced track even when the audio is in the preferred language).
        # The main audio track is the default audio track.
        if sub_files and ext == ".mkv":
            mcmd = ["ffmpeg", "-hide_banner", "-v", "error", "-y", "-i", str(tmp_video)]
            for p, _ in sub_files:
                mcmd += ["-i", str(p)]
            mcmd += ["-map", "0", "-map", "-0:s?", "-map_metadata", "0", "-map_chapters", "0"]
            for i in range(len(sub_files)):
                mcmd += ["-map", f"{i + 1}:0"]
            mcmd += ["-c", "copy", "-c:s", "srt"]
            out_auds = [x for x in media.probe(tmp_video).get("streams", []) if x.get("codec_type") == "audio"]
            if len(out_auds) > 1:
                # the main pass puts the default track first (a sound profile: the stereo mix before the 5.1)
                main_a = 0 if sound != "original" else media.pick_audio_stream(tmp_video)
                for k in range(len(out_auds)):
                    mcmd += [f"-disposition:a:{k}", "default" if k == main_a else "0"]
            # the audio tracks' language tags (the main pass drops them): from the source, track for track
            src_auds = [x for x in media.probe(video).get("streams", []) if x.get("codec_type") == "audio"]
            if len(src_auds) == len(out_auds):
                for k, x in enumerate(src_auds):
                    lang = (x.get("tags") or {}).get("language")
                    if lang and not (out_auds[k].get("tags") or {}).get("language"):
                        mcmd += [f"-metadata:s:a:{k}", f"language={lang}"]
            for i, (_, src) in enumerate(sub_files):
                if src.get("language"):
                    mcmd += [f"-metadata:s:s:{i}", f"language={src['language']}"]
                title = src.get("title") or "Clean"
                mcmd += [f"-metadata:s:s:{i}", f"title={title}"]
                disp = "forced+default" if src.get("generated") else ("forced" if src.get("forced") else "0")
                mcmd += [f"-disposition:s:{i}", disp]
            done = tdp / f"done{ext}"
            mcmd.append(str(done))
            subprocess.run(mcmd, check=True)
        else:
            done = tmp_video
        # only now is the old copy touched: a render that failed above leaves it as it was
        try:
            done.replace(out)
        except PermissionError:
            raise SystemExit(f"Cannot replace {out}: it is open in another program (a player?) or read-only. "
                             "The old copy was left as it was; close it and render again.")
        if key and made_video:
            reuse.record(out, key, made_video, log)

        # ---- sidecars: only when asked, or when the container cannot carry the tracks (embedded is
        # the default: one MKV holds audio, the full clean track and the forced track)
        sidecar_paths = []
        if sidecar is None:
            sidecar = ext != ".mkv"
        if subtitles and sidecar and sub_files:
            base = out.with_suffix("")
            used: set[str] = set()
            for i, (p, src) in enumerate(sub_files):
                lang = subs_mod.lang2(src.get("language"))
                tag = ".forced" if src.get("forced") else ""
                if not lang or lang == "und":
                    sp = base.parent / f"{base.name}{tag}.srt"
                else:
                    sp = base.parent / f"{base.name}.{lang}{tag}.srt"
                if str(sp) in used:  # two tracks with the same language
                    sp = base.parent / f"{base.name}.{lang or 'und'}{i + 1}{tag}.srt"
                used.add(str(sp))
                sp.write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
                sidecar_paths.append(str(sp))
        el = time.time() - t0

    return {"review_status": review_status, "output": str(out), "mutes": len(mutes), "skips": len(skips), "blurs": len(blurs),
            "blanks": len(blanks), "picture": picture, "sound": sound, "loudness": loudness,
            "picture_reused": reused, "encoder": "copy" if reused else enc["encoder"], "elapsed_s": round(el, 2), "main_pass_s": round(t_main, 2),
            "notes": notes, "command": pretty, "subtitles": sub_report, "cuts": plan_info.get("cuts", []),
            "subtitles_skipped": skipped_subs, "sidecars": sidecar_paths,
            "output_duration": round(media.duration(out), 3)}
