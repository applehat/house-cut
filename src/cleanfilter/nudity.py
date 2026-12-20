"""Nudity / explicit-visual detection by sampling frames and running NudeNet.

Each detected segment keeps the NudeNet bounding boxes of every sampled frame
("samples"), normalised to 0..1 of the frame size, so the renderer can blur just
those regions. A policy decides per segment whether it becomes a "skip" (cut) or
a "blur".
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import media
from .segments import clamp

EXPLICIT = [
    "FEMALE_GENITALIA_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
    "FEMALE_BREAST_EXPOSED",
    "BUTTOCKS_EXPOSED",
    "ANUS_EXPOSED",
]
SUGGESTIVE = [
    "FEMALE_BREAST_COVERED",
    "FEMALE_GENITALIA_COVERED",
    "BUTTOCKS_COVERED",
    "ANUS_COVERED",
]
# classes treated as "explicit" by the default cut/blur policy
DEFAULT_CUT_CLASSES = [
    "FEMALE_GENITALIA_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
    "ANUS_EXPOSED",
]


def sample_frames(video: Path, fps: float, width: int = 640):
    """Yield (t_seconds, bgr_ndarray) for frames sampled at the given fps via ffmpeg."""
    vf = f"fps={fps},scale='min({width},iw)':-2"
    cmd = ["ffmpeg", "-v", "error", "-i", str(video), "-vf", vf, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
         "-of", "csv=p=0", str(video)], check=True, capture_output=True, text=True).stdout.strip()
    w0, h0 = (int(x) for x in probe.split(",")[:2])
    w = min(width, w0)
    h = int(round(h0 * w / w0 / 2) * 2)
    frame_bytes = w * h * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    i = 0
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            arr = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            # ffmpeg fps filter emits frame i at time i/fps
            yield i / fps, arr
            i += 1
    finally:
        proc.stdout.close()
        proc.wait()


def apply_policy(segments: list[dict], policy: str = "auto", cut_longer_than: float = 10.0,
                 cut_classes: list[str] | None = None) -> list[dict]:
    """Set segment["action"] to "skip" or "blur".

    policy: cut  -> every segment is cut
            blur -> every segment is blurred
            auto -> cut if the segment contains a cut-class detection (explicit)
                    or is longer than cut_longer_than seconds; otherwise blur.
    """
    cut_classes = cut_classes if cut_classes is not None else DEFAULT_CUT_CLASSES
    for s in segments:
        labels = set(str(s.get("label", "")).split(", "))
        dur = s["end"] - s["start"]
        if policy == "cut":
            s["action"], s["policy_reason"] = "skip", "policy=cut"
        elif policy == "blur":
            s["action"], s["policy_reason"] = "blur", "policy=blur"
        elif labels & set(cut_classes):
            s["action"] = "skip"
            s["policy_reason"] = "explicit class: " + ", ".join(sorted(labels & set(cut_classes)))
        elif cut_longer_than and dur > cut_longer_than:
            s["action"], s["policy_reason"] = "skip", f"longer than {cut_longer_than}s"
        else:
            s["action"], s["policy_reason"] = "blur", "short / non-explicit"
    return segments


def detect(video: str | Path, fps: float = 2.0, threshold: float = 0.45,
           classes: list[str] | None = None, include_suggestive: bool = False,
           pad: float = 0.5, merge_gap: float = 1.5, min_hits: int = 1,
           batch: int = 8, resolution: int = 320, width: int = 640,
           policy: str = "auto", cut_longer_than: float = 10.0,
           cut_classes: list[str] | None = None,
           log=sys.stderr, device: str = "auto") -> dict:
    from nudenet import NudeDetector
    from .devices import pick

    dev = pick(device, "onnx")

    video = Path(video)
    dur = media.duration(video)
    classes = list(classes) if classes else list(EXPLICIT) + (SUGGESTIVE if include_suggestive else [])
    t0 = time.time()
    det = NudeDetector(inference_resolution=resolution)
    if dev == "cuda":
        # NudeNet 3.4 ignores its providers argument and creates a default session,
        # so swap in a CUDA session ourselves (falling back to CPU if that fails).
        import onnxruntime as ort
        try:
            model_path = Path(__import__("nudenet").__file__).with_name("320n.onnx")
            det.onnx_session = ort.InferenceSession(
                str(model_path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
            if "CUDAExecutionProvider" not in det.onnx_session.get_providers():
                dev = "cpu"
        except Exception as e:
            print(f"warning: NudeNet CUDA init failed ({e}); using CPU", file=sys.stderr)
            dev = "cpu"
    t_load = time.time() - t0

    # one record per sampled frame that has a hit
    frame_hits: list[dict] = []
    frames: list[dict] = []
    n_frames = 0
    buf_t: list[float] = []
    buf_img: list[np.ndarray] = []
    half = 0.5 / fps

    def flush():
        nonlocal n_frames
        if not buf_img:
            return
        results = det.detect_batch(buf_img, batch_size=batch)
        for t, img, res in zip(buf_t, buf_img, results):
            n_frames += 1
            ih, iw = img.shape[:2]
            good = [d for d in res if d["class"] in classes and d["score"] >= threshold]
            frames.append({"t": round(t, 3),
                           "detections": [{"class": d["class"], "score": round(float(d["score"]), 3)}
                                          for d in res if d["class"] in classes or d["class"] in SUGGESTIVE]})
            if good:
                best = max(good, key=lambda d: d["score"])
                boxes = []
                for d in good:
                    x, y, w, h = d["box"]
                    boxes.append([round(max(0, x) / iw, 4), round(max(0, y) / ih, 4),
                                  round(min(iw, x + w) / iw, 4), round(min(ih, y + h) / ih, 4),
                                  d["class"], round(float(d["score"]), 3)])
                frame_hits.append({"t": t, "label": best["class"], "score": round(float(best["score"]), 3),
                                   "classes": sorted({d["class"] for d in good}), "boxes": boxes})
        buf_t.clear()
        buf_img.clear()

    t1 = time.time()
    for t, img in sample_frames(video, fps, width):
        buf_t.append(t)
        buf_img.append(np.ascontiguousarray(img))
        if len(buf_img) >= batch:
            flush()
    flush()
    elapsed = time.time() - t1

    # group hits separated by <= merge_gap into segments
    groups: list[list[dict]] = []
    for h in frame_hits:
        if groups and h["t"] - groups[-1][-1]["t"] <= merge_gap + 1e-6:
            groups[-1].append(h)
        else:
            groups.append([h])

    segments = []
    for g in groups:
        labels = sorted({c for h in g for c in h["classes"]})
        segments.append({
            "start": g[0]["t"] - half - pad,
            "end": g[-1]["t"] + half + pad,
            "action": "skip",
            "reason": "nudity",
            "label": ", ".join(labels),
            "score": max(h["score"] for h in g),
            "hits": len(g),
            "samples": [{"t": round(h["t"], 3), "boxes": h["boxes"]} for h in g],
        })
    if min_hits > 1:
        segments = [s for s in segments if s["hits"] >= min_hits]
    segments = clamp(segments, dur)
    apply_policy(segments, policy, cut_longer_than, cut_classes)
    return {
        "type": "nudity",
        "video": str(video),
        "duration": round(dur, 3),
        "fps": fps,
        "device": dev,
        "threshold": threshold,
        "classes": classes,
        "policy": {"mode": policy, "cut_longer_than": cut_longer_than,
                   "cut_classes": cut_classes if cut_classes is not None else DEFAULT_CUT_CLASSES},
        "padding": pad,
        "merge_gap": merge_gap,
        "frames_sampled": n_frames,
        "model_load_s": round(t_load, 2),
        "elapsed_s": round(elapsed, 2),
        "segments": segments,
        "frame_detections": [f for f in frames if f["detections"]],
        "box_format": "samples[].boxes[] = [x1, y1, x2, y2, class, score], normalised 0..1",
    }
