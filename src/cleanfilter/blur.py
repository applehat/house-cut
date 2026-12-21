"""Region blur for 'blur' segments.

Boxes come from NudeNet samples (normalised [x1, y1, x2, y2, class, score]).
Between sampled frames, boxes are either linearly interpolated (default; matched
to the nearest box in the next sample) or held from the previous sample.

Rendering (see render.build): ffmpeg decodes, blurs and encodes the picture itself, so bit
depth, colour signalling and HDR side data stay as they are. This module only supplies:

* ``segment_filter``: the blur filter for one segment (gblur / boxblur / pixelize, strength
  from the segment's typical box size), enabled only inside that segment;
* ``mask_frame``: a small soft-edged greyscale mask per frame (255 = blurred), streamed to
  ffmpeg, scaled up there and used as the alpha of the blurred layer.

``BlurPlan.apply`` still blurs a BGR array in Python (OpenCV); it is kept for previews/tests.
"""
from __future__ import annotations

import numpy as np


def _iou_or_dist(a, b) -> float:
    acx, acy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    bcx, bcy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return (acx - bcx) ** 2 + (acy - bcy) ** 2


class BlurPlan:
    def __init__(self, segments: list[dict], mode: str = "interpolate", margin: float = 0.15,
                 hold_max_gap: float = 2.0):
        self.mode = mode
        self.margin = margin
        self.hold_max_gap = hold_max_gap
        self.segs = []
        for s in segments:
            samples = sorted(s.get("samples", []), key=lambda x: x["t"])
            self.segs.append({"start": s["start"], "end": s["end"], "samples": samples,
                              "full_frame": not samples})

    @property
    def active(self) -> bool:
        return bool(self.segs)

    def _expand(self, b):
        w, h = b[2] - b[0], b[3] - b[1]
        m = self.margin
        return [max(0.0, b[0] - w * m), max(0.0, b[1] - h * m),
                min(1.0, b[2] + w * m), min(1.0, b[3] + h * m)]

    def boxes_at(self, t: float) -> list[list[float]] | None:
        """Return boxes for time t, [] if nothing to blur, or None for full-frame blur."""
        for seg in self.segs:
            if not (seg["start"] <= t <= seg["end"]):
                continue
            if seg["full_frame"]:
                return None
            smp = seg["samples"]
            prev = None
            nxt = None
            for s in smp:
                if s["t"] <= t:
                    prev = s
                elif nxt is None:
                    nxt = s
            boxes: list[list[float]] = []
            if prev is None:
                # before first sample: hold first sample's boxes
                boxes = [list(b[:4]) for b in smp[0]["boxes"]]
            elif nxt is None or self.mode == "hold":
                boxes = [list(b[:4]) for b in prev["boxes"]]
                if nxt is None and self.mode == "interpolate":
                    pass
            else:
                span = nxt["t"] - prev["t"]
                f = (t - prev["t"]) / span if span > 0 else 0.0
                used = set()
                for b in prev["boxes"]:
                    best, bd = None, 1e9
                    for j, c in enumerate(nxt["boxes"]):
                        if j in used:
                            continue
                        d = _iou_or_dist(b, c)
                        if d < bd:
                            best, bd = j, d
                    if best is not None and bd < 0.75 ** 2:
                        used.add(best)
                        c = nxt["boxes"][best]
                        boxes.append([b[k] + (c[k] - b[k]) * f for k in range(4)])
                    else:
                        boxes.append(list(b[:4]))
                # boxes that appear only in the next sample fade in by being included
                for j, c in enumerate(nxt["boxes"]):
                    if j not in used:
                        boxes.append(list(c[:4]))
            return [self._expand(b) for b in boxes]
        return []

    def apply(self, frame: np.ndarray, t: float, method: str = "gaussian", strength: float = 1.0) -> np.ndarray:
        boxes = self.boxes_at(t)
        if boxes == []:
            return frame
        import cv2
        h, w = frame.shape[:2]
        if boxes is None:
            boxes = [[0, 0, 1, 1]]
        for b in boxes:
            x1, y1 = int(b[0] * w), int(b[1] * h)
            x2, y2 = int(np.ceil(b[2] * w)), int(np.ceil(b[3] * h))
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            roi = frame[y1:y2, x1:x2]
            if method == "pixelate":
                f = max(2, int(min(x2 - x1, y2 - y1) / (12 / strength)))
                small = cv2.resize(roi, (max(1, (x2 - x1) // f), max(1, (y2 - y1) // f)), interpolation=cv2.INTER_LINEAR)
                frame[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
                continue
            if method == "box":
                k = max(3, int(min(x2 - x1, y2 - y1) * 0.25 * strength) | 1)
                blurred = cv2.blur(roi, (k, k))
                blurred = cv2.blur(blurred, (k, k))
            else:
                sigma = max(3.0, min(x2 - x1, y2 - y1) * 0.12 * strength)
                blurred = cv2.GaussianBlur(roi, (0, 0), sigmaX=sigma, sigmaY=sigma)
                blurred = cv2.GaussianBlur(blurred, (0, 0), sigmaX=sigma, sigmaY=sigma)
            # soft elliptical mask so the blur has no hard rectangle edge
            mask = np.zeros(roi.shape[:2], np.float32)
            cv2.ellipse(mask, ((x2 - x1) // 2, (y2 - y1) // 2),
                        (max(1, int((x2 - x1) * 0.5)), max(1, int((y2 - y1) * 0.5))), 0, 0, 360, 1.0, -1)
            k = max(3, int(min(x2 - x1, y2 - y1) * 0.15) | 1)
            mask = cv2.GaussianBlur(mask, (k, k), 0)[..., None]
            frame[y1:y2, x1:x2] = (blurred * mask + roi * (1 - mask)).astype(np.uint8)
        return frame


MASK_W = 480  # mask stream width (height follows the aspect); ffmpeg scales it up smoothly


def mask_size(w: int, h: int) -> tuple[int, int]:
    mw = min(MASK_W, w)
    mh = max(2, int(round(mw * h / w / 2)) * 2)
    return mw, mh


def mask_frame(plan: BlurPlan, t: float, mw: int, mh: int) -> np.ndarray | None:
    """Greyscale mask (mh x mw, uint8) for time t: soft ellipses over the boxes, as in apply().
    None = nothing to blur at t."""
    boxes = plan.boxes_at(t)
    if boxes == []:
        return None
    if boxes is None:
        return np.full((mh, mw), 255, np.uint8)
    import cv2
    m = np.zeros((mh, mw), np.float32)
    for b in boxes:
        x1, y1 = b[0] * mw, b[1] * mh
        x2, y2 = b[2] * mw, b[3] * mh
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        one = np.zeros_like(m)
        cv2.ellipse(one, (int(round((x1 + x2) / 2)), int(round((y1 + y2) / 2))),
                    (max(1, int(round((x2 - x1) / 2))), max(1, int(round((y2 - y1) / 2)))), 0, 0, 360, 1.0, -1)
        k = max(3, int(min(x2 - x1, y2 - y1) * 0.15) | 1)
        np.maximum(m, cv2.GaussianBlur(one, (k, k), 0), out=m)
    return (np.clip(m, 0, 1) * 255 + 0.5).astype(np.uint8)


def typical_box_px(seg: dict, w: int, h: int, margin: float) -> float:
    """Median of min(box width, box height) in pixels over a segment's samples (frame size if none)."""
    sizes = []
    for smp in seg.get("samples") or []:
        for b in smp.get("boxes") or []:
            bw, bh = (b[2] - b[0]) * w * (1 + 2 * margin), (b[3] - b[1]) * h * (1 + 2 * margin)
            sizes.append(min(bw, bh))
    if not sizes:
        return float(min(w, h))
    return float(np.median(sizes))


def segment_filter(seg: dict, w: int, h: int, method: str, strength: float, margin: float) -> str:
    """ffmpeg filter that blurs the whole frame like apply() would blur a box of this segment's
    typical size; enabled only inside the segment (disabled filters pass frames through)."""
    px = typical_box_px(seg, w, h, margin)
    en = f"enable='between(t,{float(seg['start']):.3f},{float(seg['end']):.3f})'"
    if method == "pixelate":
        f = max(2, int(px / (12 / strength)))
        return f"pixelize=width={f}:height={f}:{en}"
    if method == "box":
        r = max(1, int(px * 0.25 * strength) // 2)
        r = min(r, min(w, h) // 2 - 1)
        cr = max(1, min(r // 2, min(w, h) // 4 - 1))
        return f"boxblur=luma_radius={r}:luma_power=2:chroma_radius={cr}:chroma_power=2:{en}"
    # two Gaussian passes of sigma s (apply()) = one pass of s * sqrt(2)
    sigma = min(1000.0, max(3.0, px * 0.12 * strength) * 2 ** 0.5)
    return f"gblur=sigma={sigma:.1f}:steps=3:{en}"
