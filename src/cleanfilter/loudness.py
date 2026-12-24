"""Loudness of the clean edition: a cinema mix made comfortable on a TV or sound bar at normal volume.

A cinema mix has quiet speech and loud action. Two settings narrow that, both off unless chosen: "clearer"
(speech up, loud scenes gently down) and "night" (stronger). They run after the mutes and before the encoder:

* On a surround track the dialogue (centre) channel and the other channels are levelled separately. Speech comes
  up without the music, an explosion does not push the speech down, and muting the dialogue channel does not change
  the level of the other channels. A track without a centre channel is levelled as a whole.
* The levels put ordinary speech near -24 LUFS and a film with some action near -23, the level of broadcast TV (EBU
  R128: -23, ATSC A/85: -24), so a film needs the same volume as a TV programme. The gain follows the sound itself:
  one pass, no measuring run first. The price is that a film mixed far from the usual level stays some dB off.
* A limiter last keeps the peaks below full scale, with room for what the encoder adds.

A muted word stays muted: every step only multiplies the samples by a gain, so digital silence stays digital silence
however far the gain has come up, and nothing here resamples or smears. The limiter looks 5 ms ahead and its delay
is taken off again (latency=1), so sound and picture stay together.

The numbers come from scripts/experiments/loudness_eval.py; docs/how-it-works/render.md has the table.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

LOUDNESS = ("off", "clearer", "night")
LABELS = {"off": "Off", "clearer": "Clearer speech", "night": "Night"}

# (threshold dB, ratio, make-up gain dB): below the threshold the sound gets the make-up gain, above it every
# `ratio` dB of the source become 1 dB
LEVELS = {
    "clearer": {"centre": (-38, 2, 12), "others": (-36, 2.5, 3), "whole": (-38, 2.5, 13)},
    "night": {"centre": (-38, 3, 14), "others": (-42, 3, 5), "whole": (-40, 4, 16)},
}
RELEASE = {"centre": 800, "others": 600, "whole": 800}   # ms: slow, so the background does not breathe with the speech
# The stereo mix has the dialogue in both sides at full level, 3 dB more than one centre speaker gives. The surround
# track gets the same 3 dB here, so speech sits the same way in both; the stereo mix gets nothing extra.
SURROUND_SPEECH_DB = 3.0
CEILING_DB = -3.0        # of the samples; peaks between samples and the encoder come on top


def default_loudness() -> str:
    v = (os.environ.get("CLEANFILTER_LOUDNESS") or "off").strip().lower()
    return v if v in LOUDNESS else "off"


def _amp(db: float) -> str:
    return f"{10 ** (db / 20):.5f}"


def _level(setting: str, part: str) -> str:
    th, ratio, gain = LEVELS[setting][part]
    return (f"acompressor=threshold={_amp(th)}:ratio={ratio}:attack=20:release={RELEASE[part]}:makeup={_amp(gain)}:"
            "knee=6:detection=rms:link=average")


LIMITER = f"alimiter=limit={_amp(CEILING_DB)}:attack=5:release=100:level=false:latency=1"


def whole(setting: str) -> str:
    """The filters for a track that is levelled as one: mono, stereo, or no usable centre channel."""
    return f"aformat=sample_fmts=fltp,{_level(setting, 'whole')},{LIMITER}"


def surround(src: str, outs: list[tuple[str, str]], names: list[str], layout: str, setting: str, tag: str) -> list[str]:
    """Filter statements for a surround track with a centre channel. outs: [("stereo" | "surround", label)], all made
    from the same levelled channels; names: the channels of `layout`, which the track is converted to first."""
    n = len(outs)
    rest = [c for c in names if c != "FC"]
    split = lambda lab, x: [f"[{tag}{x}{k}]" for k in range(n)] if n > 1 else [lab]
    cs, os_ = split(f"[{tag}c]", "c"), split(f"[{tag}o]", "o")
    more = f",asplit={n}" if n > 1 else ""
    st = [f"{src}aformat=sample_fmts=fltp:channel_layouts={layout},asplit=2[{tag}x][{tag}y]",
          f"[{tag}x]pan=mono|c0=FC,{_level(setting, 'centre')}{more}" + "".join(cs),
          f"[{tag}y]pan={layout}|" + "|".join(f"{c}={c}" for c in rest) + f",{_level(setting, 'others')}{more}" + "".join(os_)]
    for k, (kind, out) in enumerate(outs):
        a, b = f"[{tag}a{k}]", f"[{tag}b{k}]"
        if kind == "stereo":   # the balance of render.STEREO_MIX
            st += [f"{cs[k]}pan=stereo|c0=c0|c1=c0{a}", f"{os_[k]}pan=stereo|c0=FL+0.5*SL|c1=FR+0.5*SR{b}"]
        else:
            st.append(f"{cs[k]}pan={layout}|FC={_amp(SURROUND_SPEECH_DB)}*c0{a}")
            b = os_[k]
        st.append(f"{a}{b}amix=inputs=2:normalize=0,{LIMITER}{out}")
    return st


def measure(path: Path, stream: int = 0) -> dict:
    """{"I", "LRA", "peak"}: integrated loudness (LUFS), loudness range (LU) and true peak (dBTP) of an audio track."""
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-nostats", "-i", str(path), "-map", f"0:a:{stream}", "-af",
                        "ebur128=peak=true:framelog=quiet", "-f", "null", "-"], capture_output=True, text=True)
    s = r.stderr.split("Summary:")[-1]
    out = {}
    for k, name in (("I", "I"), ("LRA", "LRA"), ("peak", "Peak")):
        m = re.search(rf"\b{name}: +(-?[\d.]+|-?inf|nan)", s)
        if r.returncode or not m:
            raise RuntimeError(f"cannot measure {path}: {r.stderr.strip()[-300:]}")
        out[k] = float(m[1])
    return out


# ---------------------------------------------------------------- the same excerpt in every setting
PRE = 10.0    # seconds decoded before the excerpt: clean pictures after the seek, and the levels have settled


def parse_time(text: str) -> float:
    """"1:02:03", "62:03" or "3723" -> seconds."""
    try:
        t = 0.0
        for p in str(text).split(":"):
            t = t * 60 + float(p)
    except ValueError:
        t = -1.0
    if not 0 <= t < 360000:
        raise SystemExit(f"Not a time in the film: {text!r} (use 1:02:03 or seconds)")
    return t


def samples(video: Path, out_dir: Path, at: float | None = None, seconds: float = 60.0, sound: str = "stereo",
            review: Path | None = None, log=sys.stderr) -> list[dict]:
    """Write the same excerpt once per setting into `out_dir`, plus one file with every setting as a sound track of
    its own. Picture as the 1080p SDR profile makes it. With a review its mutes are applied, and its cut and blurred
    scenes are black and silent. Returns [{"setting", "path", "I", "LRA", "peak"}] (measured on the first track)."""
    from . import media, render
    from .segments import merge, read_json
    video = Path(video)
    info = media.probe(video)
    dur = float(info["format"].get("duration") or media.duration(video))
    seconds = min(float(seconds), dur)
    if seconds <= 0:
        raise SystemExit("The excerpt needs a length above 0 seconds")
    at = dur * 0.4 if at is None else at
    if at >= dur:
        raise SystemExit(f"The film is only {dur:.0f} s long")
    at = min(at, dur - seconds)
    doc = read_json(review) if review else {}
    track = media.pick_audio_stream(video, language=(doc.get("analysis") or {}).get("language") or "en")
    auds = [s for s in info["streams"] if s["codec_type"] == "audio"]
    if not auds:
        raise SystemExit("The film has no sound")
    st, lay = auds[track], media.layout_of(auds[track])
    vs = next((s for s in info["streams"] if s["codec_type"] == "video"
               and not s.get("disposition", {}).get("attached_pic")), None)
    begin = max(0.0, at - PRE)
    pre = at - begin

    near = [s for s in doc.get("segments", []) if s.get("action") in ("mute", "cut", "skip", "blur")
            and float(s["end"]) > begin and float(s["start"]) < at + seconds]
    shift = lambda xs: merge([{"start": max(0.0, float(s["start"]) - begin), "end": float(s["end"]) - begin,
                               "action": "mute"} for s in xs], gap=0.0)
    hidden = [s for s in near if s["action"] != "mute"]
    # a mute goes to the dialogue channel only where the review has that decision for this track; no listening here
    from . import muteplan
    auto = muteplan.auto_spans(near) if (doc.get("mute_plan") or {}).get("stream") == track else []
    only = [x for x in render.forced_spans(near) + auto if x.get("centre_only")]
    keys = {(x["start"], x["end"]) for x in only}
    every = hidden + [s for s in near if s["action"] == "mute" and (float(s["start"]), float(s["end"])) not in keys]
    mode = ((doc.get("audio") or {}).get("mute_mode") or render.DEFAULT_MUTE_MODE).lower()

    fc, src = [], "[lsin]"
    fc.append(f"[0:a:{track}]anull{src}")
    if near:
        use = lay if mode == "centre" and lay["centre"] is not None and lay["ffmpeg_layout"] else None
        fc += render.mute_graph(src, "[lsm]", render._mute_expr(shift(near)), use,
                                render._mute_expr(shift(every)) or None, "ls")
        src = "[lsm]"
    fc.append(f"{src}asplit={len(LOUDNESS)}" + "".join(f"[ls{k}]" for k in range(len(LOUDNESS))))
    cut = f"trim=start={pre:.3f}:duration={seconds:.3f},"
    amaps: list[str] = []
    codecs: list[str] = []
    per = 0      # sound tracks per setting
    for k, setting in enumerate(LOUDNESS):
        stmts, outs = render.sound_outputs(track, f"[ls{k}]", "", st, sound, ".mkv", f"lp{k}", setting)
        fc += stmts
        per = len(outs)
        for j, o in enumerate(outs):
            i = len(amaps) // 2
            fc.append(f"{o['map']}a{cut}asetpts=PTS-STARTPTS[lso{i}]")
            amaps += ["-map", f"[lso{i}]"]
            title = LABELS[setting] + (f" ({o['title']})" if per > 1 else "")
            codecs += [f"-c:a:{i}", o["codec"][0], f"-b:a:{i}", o["codec"][1], f"-metadata:s:a:{i}", f"title={title}",
                       f"-disposition:a:{i}", "default" if i == 0 else "0"]
    vmap: list[str] = []
    if vs:
        filters = [cut + "setpts=PTS-STARTPTS"]
        black = render._mute_expr([{"start": x["start"] - pre, "end": x["end"] - pre} for x in shift(hidden)])
        if black:
            filters.append(f"drawbox=x=0:y=0:w=iw:h=ih:color=black:t=fill:enable='{black}'")
        fc.append(f"[0:{vs['index']}]" + ",".join(filters + render.picture_plan(vs, "1080p-sdr")["filters"] + ["format=yuv420p"]) + "[lsv]")
        vmap = ["-map", "[lsv]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    h, m, sec = int(at) // 3600, int(at) // 60 % 60, int(at) % 60
    base = f"{render.plex_stem(video)} at {h}h{m:02d}m{sec:02d}s"
    print(f"[loudness] {seconds:.0f} s from {h}:{m:02d}:{sec:02d}, " + (f"{len(near)} mutes, cuts or blurs of the review applied"
          if review else "no review found: nothing is muted"), file=log, flush=True)
    both = out_dir / f"{base} - all settings.mkv"
    cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-v", "error", "-y", "-ss", f"{begin:.3f}", "-i", str(video),
           *media.filter_complex_args(";".join(fc)), *vmap, *amaps, *codecs, "-map_metadata", "-1", "-map_chapters", "-1", str(both)]
    if subprocess.run(cmd).returncode:
        raise SystemExit("ffmpeg could not make the excerpt")
    res = []
    for k, setting in enumerate(LOUDNESS):
        one = out_dir / f"{base} - {k + 1} {LABELS[setting].lower()}.mkv"
        cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-v", "error", "-y", "-i", str(both)] + (["-map", "0:v"] if vs else [])
        for j in range(per):
            cmd += ["-map", f"0:a:{k * per + j}", f"-disposition:a:{j}", "default" if j == 0 else "0"]
        if subprocess.run(cmd + ["-c", "copy", str(one)]).returncode:
            raise SystemExit("ffmpeg could not write the excerpt")
        res.append({"setting": setting, "path": str(one), **measure(one)})
    return res
