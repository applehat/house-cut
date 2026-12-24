"""Gentle cuts and bridge cards: the timing maths behind every cut in a rendered edition.

A cut used to be a hard splice. Now every cut is planned first:

1. Edges are snapped outward (the cut only ever grows, so flagged content is never exposed) to a
   shot boundary or a dialogue gap within about a second, so a cut does not chop a shot or a line.
2. Each cut gets a *treatment*, stored per segment in the review JSON:
   * ``plain``  - gentle cut: a quick dip to black (video) and a short audio crossfade.
   * ``bridge`` - the picture fades to black, a card ("Skipped 1:19" + a one-line summary of
     what the story lost) is shown for a few seconds, and the picture fades back in.
     Default for "sex scene" segments and any cut of BRIDGE_MIN_S seconds or more.
   * ``obscure`` - reserved for a later version (cover the picture, keep the sound); rendered
     as ``bridge`` for now.
3. The output timeline is: kept piece, [card], kept piece, ... A bridge card adds time back;
   a plain join keeps the length (the crossfade overlaps audio that reaches a few hundredths of a
   second into the cut on each side), so subtitles only shift by "removed - inserted".

Everything here is pure (no ffmpeg) and unit tested in tests/test_cutplan.py, except
probe_shot_bounds() which runs ffmpeg's scene-change score on a short window around an edge.
"""
from __future__ import annotations

import math
import re
import subprocess
import textwrap
from dataclasses import dataclass, field

TREATMENTS = ("bridge", "plain", "obscure")     # ways to take the scene out of the film
BLANK = "blank"        # black and silent for its length: nothing is taken out, so render.py keeps it out of the plan
CHOICES = (BLANK, *TREATMENTS)      # what a review may say
BRIDGE_CATEGORIES = ("sex scene",)
BRIDGE_MIN_S = 5.0     # cuts at least this long get a bridge card unless the reviewer says otherwise
SNAP_WINDOW_S = 1.0    # how far an edge may move outward to reach a shot boundary / dialogue gap
MIN_KEEP_S = 1.5       # a sliver of film shorter than this between two cuts is cut as well
DIP_S = 0.25           # plain cut: fade to black over the last DIP_S and back in over the first DIP_S
XFADE_S = 0.12         # plain cut: audio crossfade length (centred on the join)
FADE_S = 0.75          # bridge: fade to / from black (picture and sound)
CARD_FADE_S = 0.5      # bridge: card text fades in / out over this
CARD_MIN_S, CARD_MAX_S = 3.5, 9.0
FALLBACK_TEXT = "Scene removed."


def default_treatment(seg: dict) -> str:
    """Treatment for a cut segment that has none stored yet."""
    if (seg.get("category") or "") in BRIDGE_CATEGORIES:
        return "bridge"
    try:
        dur = float(seg["end"]) - float(seg["start"])
    except (KeyError, TypeError, ValueError):
        dur = 0.0
    return "bridge" if dur >= BRIDGE_MIN_S else "plain"


def treatment_of(seg: dict) -> str:
    t = seg.get("treatment")
    return t if t in TREATMENTS else default_treatment(seg)


def fmt_skipped(seconds: float) -> str:
    """1:19 / 0:24 / 1:02:05 (rounded to whole seconds, at least 0:01)."""
    s = max(1, int(round(seconds)))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def card_title(seconds: float) -> str:
    return f"Skipped {fmt_skipped(seconds)}"


def card_body(text: str | None) -> str:
    t = re.sub(r"\s+", " ", (text or "")).strip()
    return t or FALLBACK_TEXT


def card_seconds(title: str, body: str) -> float:
    """On-screen time for a card: about 2 words per second on a TV across the room, plus time to
    notice the card, plus the text fades; clamped to [CARD_MIN_S, CARD_MAX_S]."""
    words = len((title + " " + body).split())
    return round(min(CARD_MAX_S, max(CARD_MIN_S, 1.5 + 2 * CARD_FADE_S + words / 2.2)), 2)


def wrap_lines(text: str, width: int = 34) -> list[str]:
    return textwrap.wrap(text, width=width, break_long_words=True) or [""]


@dataclass
class Cut:
    start: float                 # original timeline, after snapping
    end: float
    treatment: str = "plain"
    text: str = ""               # card body (summary) - bridge only
    ids: list = field(default_factory=list)
    orig_start: float = 0.0      # before snapping
    orig_end: float = 0.0
    snapped: dict = field(default_factory=dict)  # {"start": reason, "end": reason}
    frame: float = 0.0           # frame duration once quantised (card length is whole frames)

    @property
    def length(self) -> float:
        return self.end - self.start

    @property
    def bridge(self) -> bool:
        return self.treatment in ("bridge", "obscure")

    @property
    def title(self) -> str:
        return card_title(self.length)

    @property
    def body(self) -> str:
        return card_body(self.text)

    @property
    def card_s(self) -> float:
        if not self.bridge:
            return 0.0
        s = card_seconds(self.title, self.body)
        return round(s / self.frame) * self.frame if self.frame else s

    @property
    def card_frames(self) -> int:
        return int(round(self.card_s / self.frame)) if self.frame else 0

    def as_dict(self) -> dict:
        d = {"start": round(self.start, 3), "end": round(self.end, 3), "treatment": self.treatment,
             "ids": self.ids, "original": [round(self.orig_start, 3), round(self.orig_end, 3)]}
        if self.snapped:
            d["snapped"] = self.snapped
        if self.bridge:
            d.update(card_title=self.title, card_text=self.body, card_s=round(self.card_s, 3))
        return d


# ------------------------------------------------------------------ snapping
def _in_speech(x: float, speech: list[tuple[float, float]], margin: float = 0.05) -> bool:
    return any(a + margin < x < b - margin for a, b in speech)


def snap_edge(t: float, side: str, shot_bounds: list[float], speech: list[tuple[float, float]],
              window: float = SNAP_WINDOW_S, frame: float = 0.05) -> tuple[float, str]:
    """Move one cut edge outward (side='start' -> earlier, 'end' -> later) by at most `window`.

    Preference: a shot boundary clear of speech (closest to t); else, if t splits a line of
    dialogue, the edge of that speech interval; else t unchanged. Returns (time, reason)."""
    sign = -1.0 if side == "start" else 1.0

    def outward(c: float) -> bool:
        return 0.0 <= sign * (c - t) <= window

    shots = [b for b in shot_bounds if outward(b) or abs(b - t) <= frame]
    clear = [b for b in shots if not _in_speech(b, speech)]
    if clear:
        b = min(clear, key=lambda c: abs(c - t))
        if abs(b - t) <= frame:
            return t, "on shot boundary"
        return b, "shot boundary"
    if _in_speech(t, speech):
        edges = [e for a, b in speech for e in ((a - 0.04) if side == "start" else (b + 0.04),)
                 if a + 0.05 < t < b - 0.05]
        edges = [e for e in edges if outward(e)]
        if edges:
            return min(edges, key=lambda c: abs(c - t)), "dialogue gap"
        return t, "inside dialogue (no gap within reach)"
    return t, ""


def speech_from_cues(cues: list[dict]) -> list[tuple[float, float]]:
    """Merged dialogue intervals from subtitle cues / transcript segments (sound tags ignored)."""
    iv = []
    for c in cues:
        text = re.sub(r"[\(\[][^\)\]]*[\)\]]", "", str(c.get("text", ""))).strip()
        if text:
            iv.append((float(c["start"]), float(c["end"])))
    iv.sort()
    out: list[list[float]] = []
    for a, b in iv:
        if out and a <= out[-1][1] + 0.1:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


# ------------------------------------------------------------------ planning
def plan(segs: list[dict], duration: float, shot_bounds: list[float] | None = None,
         speech: list[tuple[float, float]] | None = None, snap: bool = True,
         window: float = SNAP_WINDOW_S, min_keep: float = MIN_KEEP_S) -> list[Cut]:
    """Cut segments (review/renderer dicts with start, end, optional treatment, card_text,
    category, id) -> sorted, merged, snapped Cuts on the original timeline."""
    raw = sorted((s for s in segs if float(s["end"]) > float(s["start"])), key=lambda s: float(s["start"]))
    cuts: list[Cut] = []
    for s in raw:
        a, b = max(0.0, float(s["start"])), min(float(duration), float(s["end"])) if duration else float(s["end"])
        if b <= a:
            continue
        c = Cut(a, b, treatment_of(s), (s.get("card_text") or "").strip(),
                [s["id"]] if s.get("id") else [], a, b)
        cuts.append(c)
    cuts = _merge(cuts, 0.0)
    if snap and (shot_bounds or speech):
        for c in cuts:
            ns, rs = snap_edge(c.start, "start", shot_bounds or [], speech or [], window)
            ne, re_ = snap_edge(c.end, "end", shot_bounds or [], speech or [], window)
            c.start, c.end = max(0.0, ns), (min(float(duration), ne) if duration else ne)
            if rs and ns != c.orig_start:
                c.snapped["start"] = f"{rs} ({c.orig_start - ns:+.2f}s)"
            if re_ and ne != c.orig_end:
                c.snapped["end"] = f"{re_} ({ne - c.orig_end:+.2f}s)"
    cuts = _merge(cuts, min_keep)
    # a sliver at the very start/end of the film is cut too
    if cuts and cuts[0].start < min_keep:
        cuts[0].start = 0.0
    if cuts and duration and duration - cuts[-1].end < min_keep:
        cuts[-1].end = float(duration)
    return cuts


def _merge(cuts: list[Cut], gap: float) -> list[Cut]:
    out: list[Cut] = []
    for c in sorted(cuts, key=lambda c: c.start):
        if out and c.start <= out[-1].end + gap:
            last = out[-1]
            last.end = max(last.end, c.end)
            last.orig_end = max(last.orig_end, c.orig_end)
            last.ids += [i for i in c.ids if i not in last.ids]
            if c.bridge and not last.bridge:
                last.treatment = c.treatment
            if c.text and c.text not in last.text:
                last.text = f"{last.text} {c.text}".strip()
            last.snapped.update({k: v for k, v in c.snapped.items() if k == "end"})
        else:
            out.append(c)
    return out


def quantize(cuts: list[Cut], fps: float, duration: float) -> list[Cut]:
    """Move cut edges outward onto the frame grid (k / fps) and make card lengths whole frames.

    Video and audio of every piece then have exactly the same length, so concatenating many
    pieces and cards cannot drift A/V apart."""
    if not fps or fps <= 0:
        return cuts
    f = 1.0 / fps
    for c in cuts:
        c.frame = f
        # 0.02-frame tolerance: container timestamps are rounded to the millisecond, so an edge
        # placed on a frame's pts (e.g. a shot boundary) must not pull in the neighbouring frame
        c.start = math.floor(c.start * fps + 0.02) / fps
        e = math.ceil(c.end * fps - 0.02) / fps
        c.end = float(duration) if duration and e >= duration - f / 2 else e
    return _merge(cuts, 0.0)


def parse_fps(rate: str | None) -> float:
    """ffprobe '24000/1001' -> 23.976...; 0 when unknown."""
    try:
        n, d = (str(rate).split("/") + ["1"])[:2]
        v = float(n) / float(d)
        return v if math.isfinite(v) and 1 <= v <= 300 else 0.0
    except (ValueError, ZeroDivisionError):
        return 0.0


def kept_pieces(cuts: list[Cut], duration: float) -> list[tuple[float, float]]:
    pieces, pos = [], 0.0
    for c in cuts:
        if c.start > pos + 1e-3:
            pieces.append((pos, c.start))
        pos = max(pos, c.end)
    if pos < duration - 1e-3:
        pieces.append((pos, float(duration)))
    return pieces


@dataclass
class Item:
    """One element of the output timeline."""
    kind: str                    # "piece" | "card"
    start: float = 0.0           # piece: original-timeline range
    end: float = 0.0
    card_s: float = 0.0          # card: its length
    cut: Cut | None = None       # card: the cut it stands for
    fade_in: float = 0.0         # piece: video fade from black at its start
    fade_out: float = 0.0        # piece: video fade to black at its end
    afade_in: float = 0.0        # piece: audio fade-in (bridge joins)
    afade_out: float = 0.0
    a_ext_start: float = 0.0     # piece: audio taken from before `start` (crossfade overlap)
    a_ext_end: float = 0.0
    xfade_next: float = 0.0      # piece: crossfade length into the next piece's audio

    @property
    def length(self) -> float:
        return self.card_s if self.kind == "card" else self.end - self.start


def timeline(cuts: list[Cut], duration: float, dip: float = DIP_S, xfade: float = XFADE_S,
             fade: float = FADE_S) -> list[Item]:
    """The output timeline: pieces with their fades, and cards where bridge cuts are."""
    items: list[Item] = []
    pieces = kept_pieces(cuts, duration)
    if not pieces:
        raise ValueError("cuts cover the whole video")
    for a, b in pieces:
        items.append(Item("piece", a, b))
    # attach each cut to the join it sits on: before the first piece, between pieces, after the last
    out: list[Item] = []
    pi = 0
    for c in cuts:
        while pi < len(items) and items[pi].end <= c.start + 1e-6:
            out.append(items[pi])
            pi += 1
        prev = out[-1] if out and out[-1].kind == "piece" and abs(out[-1].end - c.start) < 1e-6 else None
        nxt = items[pi] if pi < len(items) and abs(items[pi].start - c.end) < 1e-6 else None
        if c.bridge:
            if prev:
                prev.fade_out = prev.afade_out = min(fade, prev.length / 2)
            out.append(Item("card", c.start, c.end, card_s=c.card_s, cut=c))
            if nxt:
                nxt.fade_in = nxt.afade_in = min(fade, nxt.length / 2)
        else:
            if prev:
                prev.fade_out = min(dip, prev.length / 2)
            if nxt:
                nxt.fade_in = min(dip, nxt.length / 2)
            if prev and nxt:
                x = min(xfade, prev.length / 2, nxt.length / 2, c.length)
                prev.a_ext_end = nxt.a_ext_start = x / 2
                prev.xfade_next = x
            elif prev:   # cut runs to the end of the film
                prev.afade_out = min(dip, prev.length / 2)
            elif nxt:    # cut starts at 0
                nxt.afade_in = min(dip, nxt.length / 2)
    out.extend(items[pi:])
    return out


def output_duration(items: list[Item]) -> float:
    return sum(i.length for i in items)


def retime_cuts(cuts: list[Cut]) -> list[dict]:
    """Cuts in the form subtitles.retime_cues expects: removed range + seconds inserted there."""
    return [{"start": c.start, "end": c.end, "insert": c.card_s} for c in cuts]


def map_time(t: float, cuts: list[Cut]) -> float | None:
    """Original time -> output time (None inside a cut)."""
    shift = 0.0
    for c in cuts:
        if t < c.start:
            break
        if t < c.end:
            return None
        shift += c.length - c.card_s
    return t - shift


def map_ranges(ranges: list[dict], cuts: list[Cut]) -> list[dict]:
    """Original-timeline ranges (e.g. mutes) -> output-timeline ranges, minus the cut parts."""
    out = []
    for r in ranges:
        pieces = [(float(r["start"]), float(r["end"]))]
        for c in cuts:
            nxt = []
            for a, b in pieces:
                if c.end <= a or c.start >= b:
                    nxt.append((a, b))
                    continue
                if c.start > a:
                    nxt.append((a, c.start))
                if c.end < b:
                    nxt.append((c.end, b))
            pieces = nxt
        for a, b in pieces:
            ma = map_time(a, cuts)
            mb = map_time(b - 1e-6, cuts)
            if ma is not None and mb is not None and mb > ma:
                out.append({"start": ma, "end": mb + 1e-6})
    return out


# ------------------------------------------------------------------ shot boundaries near an edge
def probe_shot_bounds(video: str, t: float, window: float = SNAP_WINDOW_S, threshold: float = 0.3,
                      timeout: float = 120) -> list[float]:
    """Shot changes within [t - window - 0.2, t + window + 0.2] by ffmpeg's scene score on a
    downscaled copy (a couple of seconds of decoding per edge)."""
    a = max(0.0, t - window - 0.2)
    dur = 2 * window + 0.4
    # An .m2ts/.ts has no index: a plain -ss lands on frames whose references are missing, which decode
    # as grey garbage, and the jump from garbage to the first clean keyframe scores as a "cut". So seek
    # a pre-roll earlier and ignore bounds before `a`. With -copyts the times include the container's
    # start time (600 s on a Blu-ray), which is subtracted.
    try:
        from . import frames
        info = frames.probe(video)
        pre, t0 = info.preroll, info.start_time
    except Exception:
        pre, t0 = 0.0, 0.0
    seek = max(0.0, a - pre)
    # -t as an INPUT option: with -copyts an output -t would not stop the decode at the window end
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-v", "info", "-ss", f"{seek:.3f}", "-t", f"{dur + a - seek:.3f}",
           "-copyts", "-i", str(video), "-map", "0:v:0", "-an", "-sn",
           "-vf", f"scale=320:-2,select='gt(scene,{threshold})',showinfo", "-f", "null", "-"]
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=timeout)
    except (subprocess.TimeoutExpired, OSError):
        return []
    out = [float(x) - t0 for x in re.findall(rb"pts_time:\s*([0-9.]+)", p.stderr)]
    return [b for b in out if b >= a + 0.05]


def scene_threshold(color_transfer: str | None) -> float:
    """ffmpeg scene-score threshold for a hard cut. PQ/HLG code values are compressed, so real
    cuts score lower (about 0.2 on Deadpool's HDR10 vs. 0.4+ on SDR; noise stays near 0.09)."""
    return 0.15 if color_transfer in ("smpte2084", "arib-std-b67") else 0.3


def probe_all_bounds(video: str, edges: list[float], window: float = SNAP_WINDOW_S, workers: int = 4,
                     threshold: float = 0.3) -> list[float]:
    from concurrent.futures import ThreadPoolExecutor
    if not edges:
        return []
    with ThreadPoolExecutor(max(1, min(workers, len(edges)))) as ex:
        res = ex.map(lambda e: probe_shot_bounds(video, e, window, threshold), edges)
        return sorted({round(b, 3) for r in res for b in r})

