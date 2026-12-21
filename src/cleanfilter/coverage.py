"""Whole-shot blur coverage for accepted nudity.

Detection hits are evidence about a shot, not a list of moments. A blur built from the hits alone
flickers: NudeNet misses frames (motion blur, turned bodies, partial views), so the region is
blurred, unblurred, blurred again inside one unchanged shot, and a viewer sees nudity pop in
between two blurs. Once a shot has accepted nudity, this module covers the whole shot, from its
first frame to its last:

* the shot's frames are re-detected densely; the region is tracked through the shot. At each
  moment the blur is the union of the boxes seen within `hold` seconds; across a longer miss the
  boxes on both sides are united (hold and grow, never shrink); before the first and after the
  last detection the nearest boxes are held to the shot's edges;
* where tracking is uncertain (few frames with a hit, a very large region, or fast motion) the
  whole frame is blurred for that shot;
* short cutaways (at most `bridge` seconds) between two covered shots are covered too (whole
  frame), so the next shot is not uncovered late; so are longer ones (up to `scene_gap`) while
  covered shots are the majority of the scene so far (shot / reverse shot in a strip club);
* adjacent covered shots become one segment; a long one is then suggested as a cut by the
  normal policy (`--cut-longer-than`), with the blur samples kept in case the reviewer prefers blur.

Pure logic: shot boundaries and dense detections come from callables, so it is tested with fakes.
"""
from __future__ import annotations

from dataclasses import dataclass

FULL = [0.0, 0.0, 1.0, 1.0]


@dataclass
class CoverageParams:
    fps: float = 6.0             # dense re-detection rate inside a covered shot
    hold: float = 0.5            # boxes seen within this many seconds are united at each moment
    margin: float = 0.25         # grow boxes by this fraction of their size on each side
    min_hit_rate: float = 0.3    # fewer frames with a hit than this -> whole-frame blur for the shot
    max_area: float = 0.35       # a region larger than this share of the frame -> whole frame
    max_speed: float = 0.6       # region centre moving faster than this (frame widths per second) -> whole frame
    bridge: float = 3.0          # uncovered stretch between two covered shots that is covered as well
    scene_gap: float = 12.0      # a longer uncovered stretch (up to this) is covered too when the covered
                                 # shots make up most of the stretch from the run's start to the next shot's end
    search: float = 20.0         # seconds searched for shot cuts on each side of a segment
    max_shot: float = 30.0       # longer shots are blurred whole-frame without dense tracking
    sample_step: float = 0.25    # spacing of the samples written for the renderer
    inside_scale: float = 0.6    # inside a shot with accepted nudity, boxes down to this fraction of the
                                 # detection threshold are covered too (a second dancer at 0.35-0.42
                                 # next to an accepted one at 0.79)
    slack: float = 0.1           # covered runs start/end this much beyond the detected cuts: ffmpeg's scene
                                 # score lands a frame or two after the decoder's first frame of a shot
    edge: float = 0.2            # hits this close to a cut do not pull that shot in (frame timing of the
                                 # cut detector and the decoder differ by a frame or two)
    cut_scale: float = 0.5       # shot cuts are found at this fraction of the cut-snapping scene threshold:
                                 # a missed cut makes a long shot (over-covered, here a 20 s "shot" that
                                 # spanned a street, a bar and the stage); a false cut is bridged anyway


def shots_around(bounds: list[float], a: float, b: float, lo: float, hi: float) -> list[tuple[float, float]]:
    """Shots overlapping [a, b], given the sorted cut times found in [lo, hi] (the search window;
    its edges count as cuts when nothing was found)."""
    cuts = sorted({c for c in bounds if lo < c < hi})
    edges = [lo] + cuts + [hi]
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)
            if edges[i + 1] > a and edges[i] <= b]


def _grow(box, m: float):
    w, h = box[2] - box[0], box[3] - box[1]
    return [max(0.0, box[0] - w * m), max(0.0, box[1] - h * m), min(1.0, box[2] + w * m), min(1.0, box[3] + h * m)]


def _overlap(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def union_clusters(boxes: list[list[float]]) -> list[list[float]]:
    """Merge overlapping boxes into their bounding boxes until none overlap (separate people stay
    separate boxes)."""
    out = [list(b[:4]) for b in boxes]
    changed = True
    while changed:
        changed = False
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                if _overlap(out[i], out[j]):
                    a, b = out[i], out.pop(j)
                    out[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    changed = True
                    break
            if changed:
                break
    return out


def track_shot(frames: list[dict], s: float, e: float, classes, threshold, p: CoverageParams) -> dict:
    """Coverage for one shot from its dense frames [{"t", "dets"}]. Returns {"full_frame", "samples",
    "hit_rate", "reason"}; samples are [{"t", "boxes": [[x1, y1, x2, y2, "COVER", 1.0]]}] from s to e."""
    from .nudity import passes
    th = ({k: v * p.inside_scale for k, v in threshold.items()} if isinstance(threshold, dict)
          else threshold * p.inside_scale)
    hits = [(f["t"], [d[:4] for d in f.get("dets", []) if passes(d, classes, th)]) for f in frames]
    hits = [(t, b) for t, b in hits if b]
    n = max(1, len(frames))
    rate = len(hits) / n
    if not hits:
        return {"full_frame": True, "samples": [], "hit_rate": 0.0, "reason": "no hit when re-detected"}
    why = None
    if rate < p.min_hit_rate:
        why = f"hit in only {len(hits)} of {len(frames)} frames"
    grown = [(t, [_grow(b, p.margin) for b in bs]) for t, bs in hits]
    if why is None and max((b[2] - b[0]) * (b[3] - b[1]) for _, bs in grown for b in bs) > p.max_area:
        why = "region larger than the area limit"
    if why is None:
        # region centre speed over spans of at least half a second (single-frame jitter ignored)
        cen = [(t, sum((b[0] + b[2]) / 2 for b in bs) / len(bs)) for t, bs in hits]
        for i, (t0, c0) in enumerate(cen):
            j = next((j for j in range(i + 1, len(cen)) if cen[j][0] - t0 >= 0.5), None)
            if j is None:
                break
            t1, c1 = cen[j]
            if abs(c1 - c0) > 0.1 and abs(c1 - c0) / (t1 - t0) > p.max_speed:
                why = "fast motion"
                break
    if why:
        return {"full_frame": True, "samples": [], "hit_rate": round(rate, 3), "reason": why}
    times = [t for t, _ in grown]

    def boxes_at(t: float) -> list[list[float]]:
        near = [b for tt, bs in grown if abs(tt - t) <= p.hold for b in bs]
        if not near:  # inside a miss longer than 2 x hold: unite both sides (hold and grow)
            before = [bs for tt, bs in grown if tt < t]
            after = [bs for tt, bs in grown if tt > t]
            near = (before[-1] if before else []) + (after[0] if after else [])
        return union_clusters(near)

    def sample(t: float) -> dict:
        # before the first / after the last hit: hold the nearest boxes to the shot's edge
        tt = min(max(t, times[0]), times[-1])
        return {"t": round(t, 3), "boxes": [b + ["COVER", 1.0] for b in boxes_at(tt)]}

    n_steps = max(1, int((e - s) / p.sample_step))
    samples = [sample(s + 1e-3)] + [sample(s + k * p.sample_step) for k in range(1, n_steps)] + [sample(e - 1e-3)]
    return {"full_frame": False, "samples": samples, "hit_rate": round(rate, 3), "reason": "tracked"}


def plan(segments: list[dict], bounds_fn, dense_fn, classes, threshold, duration: float | None = None,
         p: CoverageParams | None = None, log=None) -> tuple[list[dict], dict]:
    """Replace accepted (confirmed) nudity segments by whole-shot coverage.

    bounds_fn(lo, hi) -> sorted shot-cut times in [lo, hi]; dense_fn(a, b) -> dense frames
    [{"t", "dets"}] for [a, b). Unconfirmed segments are returned unchanged. Returns (segments, stats).
    """
    p = p or CoverageParams()
    keep = [s for s in segments if s.get("confirmed") is False]
    acc = [s for s in segments if s.get("confirmed") is not False]
    if not acc:
        return segments, {"shots": 0}
    dur = duration or max(s["end"] for s in segments) + p.search
    def hit_times(seg):
        return [sm["t"] for sm in seg.get("samples") or []] or [seg["start"], seg["end"]]
    # one search window per group of segments whose windows overlap, so shots never overlap
    groups: list[list] = []
    for seg in sorted(acc, key=lambda x: min(hit_times(x))):
        ts = hit_times(seg)
        lo, hi = max(0.0, min(ts) - p.search), min(dur, max(ts) + p.search)
        if groups and lo <= groups[-1][1]:
            groups[-1][1] = max(groups[-1][1], hi)
            groups[-1][2].append(seg)
        else:
            groups.append([lo, hi, [seg]])
    shots: dict[tuple[float, float], dict] = {}
    for lo, hi, segs in groups:
        all_ts = [t for sg in segs for t in hit_times(sg)]
        for sh in shots_around(bounds_fn(lo, hi), min(all_ts), max(all_ts), lo, hi):
            tol = p.edge if sh[1] - sh[0] > 3 * p.edge else 0.0
            mine = [sg for sg in segs if any(sh[0] + tol <= t < sh[1] - tol for t in hit_times(sg))]
            if mine:  # only shots that actually hold a hit are covered
                shots[(round(sh[0], 3), round(sh[1], 3))] = {"segs": mine}
    order = sorted(shots)
    for sh in order:
        s, e = sh
        info = shots[sh]
        if e - s > p.max_shot:
            info.update(full_frame=True, samples=[], hit_rate=None, reason=f"shot longer than {p.max_shot:.0f}s")
        else:
            info.update(track_shot(dense_fn(s, e), s, e, classes, threshold, p))
        if log:
            print(f"[nudity-cover] shot {s:.2f}-{e:.2f}: "
                  + ("whole frame (" + info["reason"] + ")" if info["full_frame"] else f"tracked, hit rate {info['hit_rate']}"),
                  file=log, flush=True)
    # runs of covered shots, bridging short uncovered gaps
    runs: list[list[tuple[float, float]]] = []
    def covered(run):
        return sum(b - a for a, b in run if shots[(a, b)]["reason"] != "bridge")

    for sh in order:
        gap = sh[0] - runs[-1][-1][1] if runs else None
        if runs and (gap <= p.bridge + 1e-6 or (
                gap <= p.scene_gap and (covered(runs[-1]) + sh[1] - sh[0]) / (sh[1] - runs[-1][0][0]) > 0.5)):
            gap = (runs[-1][-1][1], sh[0])
            if gap[1] - gap[0] > 1e-3:
                shots[gap] = {"segs": [], "full_frame": True, "samples": [], "hit_rate": None, "reason": "bridge"}
                runs[-1].append(gap)
            runs[-1].append(sh)
        else:
            runs.append([sh])
    out = []
    bridged = full = 0
    for run in runs:
        segs = [sg for sh in run for sg in shots[sh]["segs"]]
        samples = []
        for sh in run:
            info = shots[sh]
            if info["full_frame"]:
                full += 1
                bridged += info["reason"] == "bridge"
                samples += [{"t": round(sh[0] + 1e-3, 3), "boxes": [FULL + ["COVER", 1.0]]},
                            {"t": round(sh[1] - 1e-3, 3), "boxes": [FULL + ["COVER", 1.0]]}]
            else:
                samples += info["samples"]
        labels = sorted({x for sg in segs for x in str(sg.get("label", "")).split(", ") if x})
        conf = [sg.get("confirm") for sg in segs if sg.get("confirm")]
        out.append({
            "start": max(0.0, run[0][0] - p.slack), "end": min(dur, run[-1][1] + p.slack),
            "reason": "nudity", "confirmed": True,
            "label": ", ".join(labels), "score": max(sg.get("score", 0) for sg in segs),
            "hits": sum(sg.get("hits", 0) for sg in segs), "samples": samples,
            "confirm": conf[0] if len(conf) == 1 else conf,
            **({"verify": [sg["verify"] for sg in segs if sg.get("verify")]} if any(sg.get("verify") for sg in segs) else {}),
            "coverage": {"shots": [[round(a, 3), round(b, 3), shots[(a, b)]["reason"]] for a, b in run],
                         "whole_frame_shots": sum(1 for sh in run if shots[sh]["full_frame"])},
        })
    stats = {"shots": sum(len(r) for r in runs), "whole_frame_shots": full, "bridged": bridged, "segments_in": len(acc),
             "segments_out": len(out)}
    return sorted(out + keep, key=lambda s: (s["start"], s["end"])), stats
