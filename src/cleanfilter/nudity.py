"""Nudity / explicit-visual detection by sampling frames and running NudeNet.

Each detected segment keeps the NudeNet bounding boxes of every sampled frame
("samples"), normalised to 0..1 of the frame size, so the renderer can blur just
those regions. A policy decides per segment whether it becomes a "skip" (cut) or
a "blur".
"""
from __future__ import annotations

import functools
import json
import os
import shutil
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


# NudeNet 3.4 output order (nudenet.nudenet.__labels).
LABELS = [
    "FEMALE_GENITALIA_COVERED", "FACE_FEMALE", "BUTTOCKS_EXPOSED", "FEMALE_BREAST_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED", "MALE_BREAST_EXPOSED", "ANUS_EXPOSED", "FEET_EXPOSED", "BELLY_COVERED",
    "FEET_COVERED", "ARMPITS_COVERED", "ARMPITS_EXPOSED", "FACE_MALE", "BELLY_EXPOSED",
    "MALE_GENITALIA_EXPOSED", "ANUS_COVERED", "FEMALE_BREAST_COVERED", "BUTTOCKS_COVERED",
]

# Optional larger NudeNet detector (YOLOv8m, 640 px). Not bundled with the nudenet package; fetched
# on first use (like the whisper.cpp ggml models) into the app models dir.
# Source: github.com/notAI-tech/NudeNet release v3.4-weights, asset 640m.onnx (103538690 bytes).
# The plain release link (github.com/.../releases/download/v3.4-weights/640m.onnx) redirects anonymous
# clients to a login page, so we use the REST API asset URL with "Accept: application/octet-stream",
# which redirects to a signed release-assets.githubusercontent.com URL without credentials.
# Note: the NudeNet GitHub repo (and these weights) are AGPL-3.0; the PyPI package is MIT.
MODEL_640M_URL = "https://api.github.com/repos/notAI-tech/NudeNet/releases/assets/176832019"
MODEL_640M_SHA256 = "04fe3d77980780c1f8297dc6d7f942fd5b3abe6942a188f742a85241e4f634eb"
# Set to 0/false/no/off to never download (offline setups); 640m is then used only if already present.
DOWNLOAD_ENV = "CLEANFILTER_NUDENET_DOWNLOAD"


def models_dir() -> Path:
    """The app models dir (same resolution as whisper.cpp: /config/models in the container)."""
    from .whispercpp import models_dir as _md
    return _md()


def find_model(name: str) -> Path | None:
    """Locate NudeNet weights: '320n' (bundled), '640m' (env / models dirs) or a file path."""
    if name == "320n":
        return Path(__import__("nudenet").__file__).with_name("320n.onnx")
    if name == "640m":
        cands = [os.environ.get("CLEANFILTER_NUDENET_640M"), str(models_dir() / "640m.onnx")]
        for d in (os.environ.get("CLEANFILTER_MODELS"), "/config/models", "/models",
                  str(Path.home() / ".cache" / "cleanfilter")):
            if d:
                cands.append(str(Path(d) / "640m.onnx"))
        for c in cands:
            if c and Path(c).is_file():
                return Path(c)
        return None
    p = Path(name)
    return p if p.is_file() else None


def download_enabled() -> bool:
    return os.environ.get(DOWNLOAD_ENV, "1").strip().lower() not in ("0", "false", "no", "off")


def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch(url: str, dest: Path, log=sys.stderr, label: str = "640m.onnx") -> None:
    """Stream url into dest (a temp path), logging '[nudity-download]' progress lines."""
    import urllib.error
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "cleanfilter",
                                               "Accept": "application/octet-stream"})
    t0 = time.time()
    try:
        r = urllib.request.urlopen(req, timeout=60)
    except urllib.error.URLError as e:
        # Windows: Python's OpenSSL can lack an intermediate certificate that the OS store
        # (used by curl.exe, which ships with Windows 10+) fetches on demand.
        if "CERTIFICATE_VERIFY_FAILED" in str(e) and shutil.which("curl"):
            print("[nudity-download] TLS verification failed in Python; retrying with curl", file=log, flush=True)
            subprocess.run(["curl", "-fsSL", "-H", "Accept: application/octet-stream", "-A", "cleanfilter",
                            "-o", str(dest), url], check=True, timeout=1800)
            return
        raise
    with r, open(dest, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done, next_pct, next_t = 0, 0, t0 + 10
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            now = time.time()
            pct = int(done * 100 / total) if total else None
            if (pct is not None and pct >= next_pct) or now >= next_t:
                rate = done / max(now - t0, 1e-3) / 1e6
                print(f"[nudity-download] {label}: " + (f"{pct}% " if pct is not None else "")
                      + f"({done / 1e6:.0f}" + (f"/{total / 1e6:.0f}" if total else "") + f" MB, {rate:.1f} MB/s)",
                      file=log, flush=True)
                next_pct = (pct or 0) + 10
                next_t = now + 10
    if total and dest.stat().st_size != total:
        raise IOError(f"incomplete download: {dest.stat().st_size} of {total} bytes")


def download_640m(log=sys.stderr) -> Path:
    """Download 640m.onnx into the models dir (temp file, sha256 check, atomic rename)."""
    dest = models_dir() / "640m.onnx"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + f".part{os.getpid()}")
    url = os.environ.get("CLEANFILTER_NUDENET_640M_URL") or MODEL_640M_URL
    print(f"[nudity-download] downloading NudeNet 640m.onnx (~104 MB) from {url} to {dest}", file=log, flush=True)
    t0 = time.time()
    try:
        _fetch(url, tmp, log)
        got = _sha256(tmp)
        if got != MODEL_640M_SHA256:
            raise IOError(f"sha256 mismatch for 640m.onnx: got {got}, expected {MODEL_640M_SHA256}")
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink()
    print(f"[nudity-download] downloaded 640m.onnx ({dest.stat().st_size / 1e6:.0f} MB) in {time.time() - t0:.0f}s",
          file=log, flush=True)
    return dest


def ensure_640m(log=sys.stderr) -> Path | None:
    """640m weights path, downloading them on first use. None (with a warning) if unavailable."""
    p = find_model("640m")
    if p:
        return p
    if not download_enabled():
        print(f"warning: NudeNet 640m.onnx not found and downloads are disabled ({DOWNLOAD_ENV}=0); "
              "using the bundled 320n model", file=log, flush=True)
        return None
    try:
        return download_640m(log)
    except Exception as e:  # offline, rate-limited, bad checksum, disk full... never fail the analysis
        print(f"warning: could not download NudeNet 640m.onnx ({e}); using the bundled 320n model",
              file=log, flush=True)
        return None


def resolve_model(model: str, dev: str, log=sys.stderr) -> tuple[str, Path]:
    """auto -> 640m when inference runs on CUDA (downloaded on first use), else 320n.

    An explicit '640m' is also downloaded if missing. If 640m is unavailable either way, fall back
    to the bundled 320n with a warning. Never downloads for auto on CPU (640m is too slow there).
    """
    if model == "auto":
        if dev == "cuda":
            p = ensure_640m(log)
            if p:
                return "640m", p
        return "320n", find_model("320n")
    if model == "640m":
        p = ensure_640m(log)
        if p:
            return "640m", p
        return "320n", find_model("320n")
    p = find_model(model)
    if p is None:
        raise SystemExit(f"NudeNet model {model!r} not found (use 320n, 640m, auto or a path to an .onnx file)")
    return (model if model == "320n" else p.stem), p


class NudeNetModel:
    """Minimal NudeNet runner that, unlike nudenet.NudeDetector, accepts rectangular inputs.

    Pre/post-processing follow nudenet 3.4: pad bottom/right to the input aspect, resize,
    scores >= 0.2, NMS(score 0.25, IoU 0.45). With a square input and no crop the result is
    the same as NudeDetector. Returns boxes normalised to the full (uncropped) frame.
    """

    def __init__(self, path: Path, dev: str = "cpu"):
        import onnxruntime as ort
        from . import devices
        providers = ["CPUExecutionProvider"]
        if dev == "cuda":
            devices.preload_onnx_dlls()
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(path), providers=providers)
        self.dev = "cuda" if "CUDAExecutionProvider" in self.session.get_providers() else "cpu"
        self.input_name = self.session.get_inputs()[0].name

    def detect(self, imgs: list[np.ndarray], in_w: int, in_h: int, crop: tuple[float, float] | None = None,
               batch: int = 8) -> list[list[list]]:
        import cv2
        out: list[list[list]] = []
        for i in range(0, len(imgs), batch):
            blobs, metas = [], []
            for img in imgs[i:i + batch]:
                fh, fw = img.shape[:2]
                y0 = int(crop[0] * fh) if crop else 0
                y1 = int(round(crop[1] * fh)) if crop else fh
                pic = img[y0:y1]
                h, w = pic.shape[:2]
                s = max(w / in_w, h / in_h)
                pad = cv2.copyMakeBorder(pic, 0, max(0, int(round(in_h * s)) - h), 0,
                                         max(0, int(round(in_w * s)) - w), cv2.BORDER_CONSTANT)
                blobs.append(cv2.dnn.blobFromImage(pad, 1 / 255.0, (in_w, in_h), (0, 0, 0), swapRB=True, crop=False))
                metas.append((s, y0, fw, fh, w, h))
            res = self.session.run(None, {self.input_name: np.vstack(blobs)})[0]
            for j, (s, y0, fw, fh, w, h) in enumerate(metas):
                out.append(_postprocess(res[j], s, y0, fw, fh, w, h))
        return out


def _postprocess(raw: np.ndarray, s: float, y0: int, fw: int, fh: int, w: int, h: int) -> list[list]:
    import cv2
    o = np.transpose(raw)
    scores = o[:, 4:]
    mx = scores.max(1)
    keep = mx >= 0.2
    o, scores, mx = o[keep], scores[keep], mx[keep]
    cls = scores.argmax(1)
    boxes = []
    for cx, cy, bw, bh in o[:, :4]:
        x, y = max(0.0, min((cx - bw / 2) * s, w)), max(0.0, min((cy - bh / 2) * s, h))
        boxes.append([float(x), float(y), float(min(bw * s, w - x)), float(min(bh * s, h - y))])
    idx = cv2.dnn.NMSBoxes(boxes, [float(v) for v in mx], 0.25, 0.45) if boxes else []
    dets = []
    for k in np.array(idx).flatten():
        x, y, bw, bh = boxes[k]
        dets.append([round(x / fw, 4), round((y + y0) / fh, 4), round((x + bw) / fw, 4),
                     round((y + bh + y0) / fh, 4), LABELS[int(cls[k])], round(float(mx[k]), 3)])
    return dets


def picture_rows(frames: list[np.ndarray], black: float = 16.0, min_bars: float = 0.06,
                 safety: float = 0.01) -> tuple[float, float] | None:
    """Letterbox detection from a few frames: (top, bottom) fractions of the picture, or None.

    A row belongs to the picture if its mean brightness exceeds `black` in (nearly) every frame: the
    80th percentile over frames, so a few full-height frames (an IMAX-ratio scene, a title card)
    cannot cancel the bars of the rest of the film. Uniform frames (std < 3: a flat grey frame from a
    seek that landed before a keyframe, a black frame) carry no information and are skipped.
    With fewer than 5 usable frames the brightest row wins (any frame). Cropping only happens when the
    bars take at least `min_bars` of the height; `safety` keeps a margin.
    """
    frames = [f for f in frames if f.astype(np.float32).std() >= 3.0]
    if not frames:
        return None
    means = np.stack([f.astype(np.float32).mean(axis=(1, 2)) for f in frames])
    acc = means.max(axis=0) if len(frames) < 5 else np.percentile(means, 50, axis=0)
    rows = np.where(acc > black)[0]
    if not len(rows):
        return None
    n = len(acc)
    y0, y1 = rows[0] / n, (rows[-1] + 1) / n
    if (1.0 - (y1 - y0)) < min_bars:
        return None
    return max(0.0, y0 - safety), min(1.0, y1 + safety)


def input_geometry(resolution: int, crop: tuple[float, float] | None, frame_w: int, frame_h: int) -> tuple[int, int]:
    """Model input (w, h): square without crop; with crop, height = resolution and width following
    the picture aspect (multiple of 32), so a 2.39:1 film is not squeezed into a mostly padded square."""
    if not crop:
        return resolution, resolution
    aspect = frame_w / (frame_h * (crop[1] - crop[0]))
    return max(resolution, int(round(aspect * resolution / 32)) * 32), resolution


# Codecs NVIDIA NVDEC can decode depend on the GPU generation. Maxwell GM204 (Quadro M4000)
# decodes MPEG-2, VC-1 and H.264 (and MPEG-4 ASP partially) but not HEVC/VP9/AV1.
# With CLEANFILTER_HWDECODE=auto we only try CUDA for codecs every NVDEC generation supports;
# =cuda tries CUDA for any codec (falls back to CPU if ffmpeg fails).
NVDEC_SAFE_CODECS = {"h264", "mpeg2video", "vc1", "mpeg1video"}
# Newer codecs are tried in auto mode on GPUs known to decode them (Turing and later: HEVC 10-bit,
# VP9; Ampere and later: AV1). Any ffmpeg failure still falls back to CPU decoding.
NVDEC_MIN_CC = {"hevc": (7, 5), "vp9": (7, 5), "av1": (8, 0)}


@functools.lru_cache(maxsize=32)
def _video_dims(video: str) -> tuple[int, int]:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
         "-of", "csv=p=0", video], check=True, capture_output=True, text=True).stdout
    # an .m2ts lists the stream twice (once inside its program): use the first non-empty line
    line = next(l for l in probe.splitlines() if l.strip())
    w, h = (int(x) for x in line.strip().split(",")[:2])
    return w, h


def _video_codec(video: Path) -> str | None:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name",
             "-of", "json", str(video)], check=True, capture_output=True, text=True).stdout
        return (json.loads(out).get("streams") or [{}])[0].get("codec_name")
    except Exception:
        return None


def choose_hwdecode(video: Path, mode: str | None = None) -> tuple[bool, str]:
    """Return (use_cuda, reason)."""
    from . import devices
    mode = (mode or os.environ.get("CLEANFILTER_HWDECODE") or "auto").strip().lower()
    if mode in ("cpu", "off", "none", "0"):
        return False, "disabled (CLEANFILTER_HWDECODE=cpu)"
    if not devices.cuda_available():
        return False, "no NVIDIA GPU"
    codec = _video_codec(video)
    if mode == "cuda":
        return True, f"forced (codec {codec})"
    if codec in NVDEC_SAFE_CODECS:
        return True, f"codec {codec} supported by NVDEC"
    cc = devices.compute_capability()
    for c, min_cc in NVDEC_MIN_CC.items():
        if codec == c and cc is not None and cc >= min_cc:
            return True, f"codec {codec} supported by NVDEC on compute capability {cc[0]}.{cc[1]}"
    return False, f"codec {codec} not tried on NVDEC in auto mode"


def _frames_from_ffmpeg(cmd: list[str], frame_bytes: int, w: int, h: int, fps: float, stats: dict,
                        t0: float = 0.0):
    """Run ffmpeg and yield frames. stats['frames'] counts yielded frames; raises on failure
    before the first frame so the caller can fall back."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    i = 0
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            arr = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            i += 1
            stats["frames"] = i
            # ffmpeg fps filter emits frame i at time i/fps
            yield t0 + (i - 1) / fps, arr
    finally:
        proc.stdout.close()
        err = proc.stderr.read().decode("utf-8", "replace")
        proc.stderr.close()
        rc = proc.wait()
        stats["rc"] = rc
        stats["stderr"] = err[-800:]


def sample_frames(video: Path, fps: float, width: int = 640, hwdecode: str | None = None,
                 stats: dict | None = None, start: float = 0.0, duration: float | None = None,
                 tonemap: bool = True, skip_nonref: bool | None = None):
    """Yield (t_seconds, bgr_ndarray) for frames sampled at the given fps via ffmpeg.

    Decoding tries NVIDIA NVDEC with GPU-side scaling, then NVDEC with CPU scaling, then CPU (see
    frames.HW_MODES), each falling back to the next if ffmpeg fails before producing frames.
    start/duration decode only a window; returned times stay absolute. Windows are decoded with
    frames.iter_window: from a pre-roll point before `start` (an .m2ts seek otherwise lands on
    frames whose references are missing and decodes grey garbage), dropping frames before `start`,
    with a retry from further back if the first frame still looks corrupt.
    tonemap: HDR sources are tone-mapped to SDR (NudeNet was trained on SDR pictures).
    skip_nonref: skip non-reference frames when sampling sparsely (default: when fps <= 4 and the
    whole film is scanned); about 1.5x faster, frame times stay within ~2 source frames.
    """
    from . import frames as fr
    info = fr.probe(video)
    w = min(width, info.width)
    h = info.out_height(w)
    frame_bytes = w * h * 3
    stats = stats if stats is not None else {}
    use_cuda, reason = choose_hwdecode(video, hwdecode)
    modes = fr.hw_chain(use_cuda)
    if start > 0:
        st: dict = {}
        items = list(fr.iter_window(video, start, duration, fps, w, tonemap, modes, stats=st))
        stats.update(decoder=_decoder_name(st.get("decoder", modes[0])), reason=reason, preroll=st.get("preroll"),
                     attempts=st.get("attempts"), frames=len(items))
        yield from items
        return
    if skip_nonref is None:
        skip_nonref = fps <= 4
    notes = []
    for i, mode in enumerate(modes):
        cmd = fr._window_cmd(video, info, 0.0, duration, fps, w, tonemap, 0.0, mode, None, skip_nonref=skip_nonref)
        # Record the choice up front so callers can log it as soon as the first frame arrives.
        why = reason if not notes else f"{reason}; " + "; ".join(notes)
        stats.update(decoder=_decoder_name(mode), reason=why)
        st: dict = {"frames": 0}
        failed = False
        try:
            for item in _frames_from_ffmpeg(cmd, frame_bytes, w, h, fps, st, start):
                yield item
        except Exception as e:  # pragma: no cover
            st["stderr"] = str(e)
            failed = True
        if st.get("frames", 0) > 0:
            if st.get("rc", 0) != 0 or failed:
                # Failed part-way: do not restart (would duplicate frames); report it.
                stats["warning"] = f"{_decoder_name(mode)} decode ended early: {st.get('stderr', '')[-300:]}"
            return
        if i == len(modes) - 1:
            return
        notes.append(f"{mode} failed ({(st.get('stderr') or '').strip()[-200:] or 'no frames'})")


def _decoder_name(mode: str) -> str:
    return {"cuda-scale": "nvdec", "cuda": "nvdec", "cpu": "cpu"}.get(mode, mode)


# ---------------------------------------------------------------------------------------------
# Temporal confirmation.
#
# A single 2 fps sample is not trusted on its own: NudeNet 320n fires on shell casings, hands,
# ears and suit panels for one or two frames. Around every coarse hit we decode a short window
# densely (confirm_fps) and track detections of the same class with a spatially consistent box.
# A hit is "confirmed" when one track lasts >= min_frames dense frames, allowing up to max_gap
# missed frames in between (real footage flickers under motion blur).
#
# Dense frames are [{"t": seconds, "dets": [[x1, y1, x2, y2, class, score], ...]}] with boxes
# normalised to 0..1, i.e. the same box format as segment samples.
# ---------------------------------------------------------------------------------------------

# NudeNet classes that show a person is in frame (used only as reported evidence).
PERSON_CLASSES = {
    "FACE_FEMALE", "FACE_MALE", "ARMPITS_EXPOSED", "ARMPITS_COVERED", "BELLY_EXPOSED", "BELLY_COVERED",
    "MALE_BREAST_EXPOSED", "FEET_EXPOSED", "FEET_COVERED", "FEMALE_BREAST_COVERED", "BUTTOCKS_COVERED",
}


def _iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _centre_dist(a, b) -> float:
    return ((((a[0] + a[2]) - (b[0] + b[2])) / 2) ** 2 + (((a[1] + a[3]) - (b[1] + b[3])) / 2) ** 2) ** 0.5


def boxes_match(a, b, min_iou: float = 0.1, max_centre: float = 0.15) -> bool:
    """Same object in consecutive dense frames: overlapping boxes or nearby centres."""
    return _iou(a, b) >= min_iou or _centre_dist(a, b) <= max_centre


def class_threshold(threshold, cls: str) -> float:
    """threshold is a float, or a {class: threshold} dict with an optional "default" key."""
    if isinstance(threshold, dict):
        return float(threshold.get(cls, threshold.get("default", 0.45)))
    return float(threshold)


def passes(d, classes, threshold) -> bool:
    return d[4] in classes and d[5] >= class_threshold(threshold, d[4])


def track_detections(frames: list[dict], classes, threshold, max_gap: int = 2) -> list[dict]:
    """Greedy per-class tracking across dense frames.

    A detection extends a track of the same class whose last hit is at most max_gap missed
    frames back and whose last box matches; otherwise it starts a new track.
    Returns tracks [{"cls", "hits": [{"i", "t", "box", "score"}]}] in creation order.
    """
    classes = set(classes)
    tracks: list[dict] = []
    for i, f in enumerate(frames):
        used: set[int] = set()
        dets = sorted((d for d in f.get("dets", []) if passes(d, classes, threshold)),
                      key=lambda d: -d[5])
        for d in dets:
            best, best_iou = None, -1.0
            for k, tr in enumerate(tracks):
                last = tr["hits"][-1]
                if k in used or tr["cls"] != d[4] or not (0 < i - last["i"] <= max_gap + 1):
                    continue
                if boxes_match(last["box"], d):
                    v = _iou(last["box"], d)
                    if v > best_iou:
                        best, best_iou = k, v
            hit = {"i": i, "t": f["t"], "box": list(d[:4]), "score": float(d[5])}
            if best is None:
                tracks.append({"cls": d[4], "hits": [hit]})
                used.add(len(tracks) - 1)
            else:
                tracks[best]["hits"].append(hit)
                used.add(best)
    return tracks


def confirm_window(frames: list[dict], classes, threshold, min_frames: int = 5,
                   max_gap: int = 2) -> dict:
    """Decide whether a dense window really contains the detected exposure.

    Returns {"confirmed", "frames", "hit_frames", "best_track", "start", "end", "tracks",
    "person_frames", "samples"}. start/end are the first/last dense hit times of all confirmed
    tracks (None when unconfirmed); samples are the confirmed tracks' boxes per dense frame,
    ready to use as segment samples for blurring.
    """
    tracks = track_detections(frames, classes, threshold, max_gap)
    good = [tr for tr in tracks if len(tr["hits"]) >= min_frames]
    classes = set(classes)
    hit_frames = sum(1 for f in frames if any(passes(d, classes, threshold) for d in f.get("dets", [])))
    person = sum(1 for f in frames if any(d[4] in PERSON_CLASSES for d in f.get("dets", [])))

    def summary(tr):
        sc = [h["score"] for h in tr["hits"]]
        return {"class": tr["cls"], "hits": len(tr["hits"]),
                "span": [round(tr["hits"][0]["t"], 3), round(tr["hits"][-1]["t"], 3)],
                "max_score": round(max(sc), 3), "mean_score": round(sum(sc) / len(sc), 3)}

    best = max(tracks, key=lambda tr: (len(tr["hits"]), max(h["score"] for h in tr["hits"])), default=None)
    out = {"confirmed": bool(good), "frames": len(frames), "hit_frames": hit_frames,
           "best_track": summary(best) if best else None, "person_frames": person,
           "tracks": [summary(tr) for tr in good], "start": None, "end": None, "samples": []}
    if good:
        out["start"] = min(tr["hits"][0]["t"] for tr in good)
        out["end"] = max(tr["hits"][-1]["t"] for tr in good)
        by_t: dict[float, list] = {}
        for tr in good:
            for h in tr["hits"]:
                by_t.setdefault(round(h["t"], 3), []).append(
                    [round(v, 4) for v in h["box"]] + [tr["cls"], round(h["score"], 3)])
        out["samples"] = [{"t": t, "boxes": by_t[t]} for t in sorted(by_t)]
    return out


def expand_samples(samples: list[dict], margin: float = 0.25, hold: float = 0.25) -> list[dict]:
    """Make blur boxes cover the exposure, not just NudeNet's tight box.

    Each box becomes the union of the matching boxes of the same class within +-hold seconds
    (so the blur does not flicker or lag a moving subject), grown by `margin` of its width and
    height on every side and clipped to the frame. Box format is kept.
    """
    out = []
    for s in samples:
        near = [o for o in samples if abs(o["t"] - s["t"]) <= hold + 1e-6]
        boxes = []
        for b in s["boxes"]:
            x1, y1, x2, y2 = b[:4]
            for o in near:
                for c in o["boxes"]:
                    if c[4] == b[4] and boxes_match(b, c):
                        x1, y1, x2, y2 = min(x1, c[0]), min(y1, c[1]), max(x2, c[2]), max(y2, c[3])
            w, h = x2 - x1, y2 - y1
            boxes.append([round(max(0.0, x1 - w * margin), 4), round(max(0.0, y1 - h * margin), 4),
                          round(min(1.0, x2 + w * margin), 4), round(min(1.0, y2 + h * margin), 4)] + list(b[4:]))
        out.append({"t": s["t"], "boxes": boxes})
    return out


def merge_confirmed(segments: list[dict], gap: float) -> list[dict]:
    """Merge confirmed segments that overlap or lie within `gap` seconds (samples concatenated)."""
    out: list[dict] = []
    for s in sorted(segments, key=lambda x: x["start"]):
        if out and s["start"] <= out[-1]["end"] + gap:
            last = out[-1]
            last["end"] = max(last["end"], s["end"])
            last["samples"] = sorted(last.get("samples", []) + s.get("samples", []), key=lambda x: x["t"])
            last["hits"] = last.get("hits", 0) + s.get("hits", 0)
            last["score"] = max(last.get("score", 0), s.get("score", 0))
            labels = set(last["label"].split(", ")) | set(s["label"].split(", "))
            last["label"] = ", ".join(sorted(x for x in labels if x))
            last["confirm"] = (last["confirm"] if isinstance(last["confirm"], list) else [last["confirm"]]) + [s["confirm"]]
        else:
            out.append(dict(s))
    return out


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


# ---------------------------------------------------------------------------------------------
# Second opinion ("verifier").
#
# NudeNet alone is not enough: on Deadpool & Wolverine (no nudity) 640m fires at 0.4-0.76 on
# skin-tight superhero suits (the yellow suit's chest panels, red spandex buttocks), eyes, a
# finger, bokeh lights and bare male chests, and those hits are stable over many frames, so the
# temporal confirmation passes them. Every NudeNet box is therefore shown to a different model:
# SigLIP (the zero-shot image-text model scenes.py already uses) looks at the box with a lot of
# context (4x and 6x the box size, so it sees the whole person, not a patch of fabric) and says
# how likely "a topless woman / bare buttocks / a naked person" is against "a clothed person / a
# person in a costume / a man's bare chest / a face / a hand / an object". A segment's verifier
# score is the median over its frames of the frame's best box.
#
# Measured on 238 labelled 640m boxes from Deadpool (2016) and Deadpool & Wolverine (tests and
# numbers in ROADMAP): AUC 0.997 per box. Per segment every false one scored <= 0.13 and every
# real strip-club moment >= 0.27, hence accept at 0.2 and a "borderline" band down to 0.05.
# Rejected alternatives: a skin-colour test in the box (red/yellow suits fail it, but so does
# real skin under coloured stage light: the strip club is lit purple; AUC 0.07, i.e. inverted),
# agreement with 320n (AUC 0.64), NudeNet's own COVERED/FACE boxes overlapping (0.39/0.49), and
# SigLIP on a tight crop (0.37-0.65: a crop of fabric or skin alone is ambiguous).
# ---------------------------------------------------------------------------------------------

VERIFY_POSITIVE = [
    "a photo of a woman's bare breasts", "a topless woman", "naked female breasts with nipples",
    "bare naked buttocks", "a naked person", "a nude woman's body",
]
VERIFY_NEGATIVE = [
    "a clothed person", "a person in a costume", "a man's bare chest", "a face", "a hand", "an object",
]
VERIFY_CONTEXT = (4.0, 6.0)   # crop side = this many times the box's longer side
VERIFY_ACCEPT = 0.2           # segment median at or above: the detection stands
VERIFY_BORDERLINE = 0.05      # between this and VERIFY_ACCEPT (or any frame >= VERIFY_PEAK): review only
VERIFY_PEAK = 0.5
VERIFY_MAX_BOXES = 3          # boxes verified per frame (highest NudeNet scores first)


def context_crop(img: np.ndarray, box, k: float, size: int = 224) -> np.ndarray:
    """Square crop of side k x the box's longer side, centred on the box, padded with black where
    it leaves the frame, resized to size x size. box is normalised [x1, y1, x2, y2, ...]. BGR in,
    BGR out."""
    import cv2
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box[0] * W, box[1] * H, box[2] * W, box[3] * H
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(8.0, max(x2 - x1, y2 - y1) * k / 2)
    a, b = int(round(cx - half)), int(round(cy - half))
    side = int(round(2 * half))
    out = np.zeros((side, side, 3), np.uint8)
    sa, sb, sc, sd = max(0, a), max(0, b), min(W, a + side), min(H, b + side)
    if sc > sa and sd > sb:
        out[sb - b:sd - b, sa - a:sc - a] = img[sb:sd, sa:sc]
    return cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA)


class Verifier:
    """SigLIP zero-shot second opinion on NudeNet boxes (see the comment block above)."""

    def __init__(self, device: str = "auto", log=sys.stderr, positive: list[str] | None = None,
                 negative: list[str] | None = None, context: tuple[float, ...] = VERIFY_CONTEXT):
        from . import scenes
        self._scenes = scenes
        self.model = scenes.SigLIP(scenes.ensure_model(log), device)
        self.positive = list(positive or VERIFY_POSITIVE)
        self.negative = list(negative or VERIFY_NEGATIVE)
        self.txt = self.model.encode_text(self.positive + self.negative)
        self.context = tuple(context)
        self.device = self.model.device
        self.boxes = 0
        self.elapsed = 0.0

    def score(self, img: np.ndarray, boxes: list) -> list[float]:
        """P(nude) per box, the mean over the context sizes."""
        import cv2
        if not boxes:
            return []
        t0 = time.time()
        crops = [cv2.cvtColor(context_crop(img, b, k), cv2.COLOR_BGR2RGB) for b in boxes for k in self.context]
        emb = self.model.encode_images(np.stack(crops))
        p = self._scenes.frame_scores(emb, self.txt, len(self.positive))
        self.boxes += len(boxes)
        self.elapsed += time.time() - t0
        return [round(float(v), 4) for v in p.reshape(len(boxes), len(self.context)).mean(axis=1)]


def segment_verify_scores(seg: dict, vcache: dict) -> list[float]:
    """Per sampled frame of a segment, the best verifier score of its explicit boxes (frames whose
    boxes were never verified are skipped). vcache maps (t rounded to 3 decimals, class) -> score."""
    out = []
    for sm in seg.get("samples") or []:
        t = round(float(sm["t"]), 3)
        vals = [vcache[(t, b[4])] for b in sm.get("boxes") or [] if len(b) > 4 and (t, b[4]) in vcache]
        if vals:
            out.append(max(vals))
    return out


def verify_verdict(scores: list[float], accept: float = VERIFY_ACCEPT, borderline: float = VERIFY_BORDERLINE,
                   peak: float = VERIFY_PEAK) -> tuple[str, dict]:
    """'accept' | 'borderline' | 'reject' | 'unverified' and a summary {score, max, frames}."""
    if not scores:
        return "unverified", {"frames": 0}
    med, mx = float(np.median(scores)), float(max(scores))
    info = {"score": round(med, 3), "max": round(mx, 3), "frames": len(scores)}
    if med >= accept:
        return "accept", info
    if med >= borderline or mx >= peak:
        return "borderline", info
    return "reject", info


def apply_verdict(seg: dict, verdict: str, info: dict, accept: float = VERIFY_ACCEPT) -> dict | None:
    """Update a (temporally confirmed or unconfirmed) segment with the second opinion.

    confirmed + accept      -> unchanged (the policy decides blur/cut)
    confirmed + borderline  -> review-only: confirmed=False, action keep
    unconfirmed + accept    -> stays review-only
    anything + reject, unconfirmed + borderline -> None (left out of the review list)
    unverified              -> unchanged
    """
    seg = dict(seg)
    if verdict == "unverified":
        return seg
    v = {"verdict": verdict, **info}
    if isinstance(seg.get("confirm"), dict):
        seg["confirm"] = dict(seg["confirm"], verify=v)
    seg["verify"] = v
    was_confirmed = seg.get("confirmed") is not False
    if verdict == "reject" or (verdict == "borderline" and not was_confirmed):
        return None
    if verdict == "borderline":
        seg.update(confirmed=False, action="keep",
                   policy_reason=(f"second opinion unsure: looks nude in a median {info['score']:.2f} of its frames "
                                  f"(needs {accept:.2f}; best frame {info['max']:.2f})"))
    elif not was_confirmed:
        seg["policy_reason"] = (seg.get("policy_reason", "") +
                                f"; second opinion says nude (score {info['score']:.2f})").lstrip("; ")
    return seg


DEFAULT_CLASS_THRESHOLDS = {"MALE_GENITALIA_EXPOSED": 0.55}


def dense_provider(video: Path, confirm_fps: float, width: int, hwdecode: str | None, run, tonemap: bool = True):
    """Return dense(start, end) -> [{"t", "dets"}]: decode only that window (input seek) and detect."""
    def dense(s: float, e: float) -> list[dict]:
        imgs, ts = [], []
        for t, img in sample_frames(video, confirm_fps, width, hwdecode=hwdecode, start=s, duration=e - s,
                                    tonemap=tonemap):
            if t >= e - 1e-6:
                break
            ts.append(t)
            imgs.append(np.ascontiguousarray(img))
        return [{"t": round(t, 3), "dets": d} for t, d in zip(ts, run(imgs, ts))]
    return dense


def confirm_segment(seg: dict, dense, dur: float | None, classes, thresholds, confirm_fps: float = 12.0,
                    min_frames: int = 5, max_gap: int = 2, extend: float = 10.0, pad: float = 0.5,
                    box_margin: float = 0.25, step: float = 1.0) -> tuple[dict, bool, int]:
    """Confirm one coarse segment with a dense re-sample of its own window.

    dense(start, end) returns dense frames. While a confirmed track touches the window edge the
    window grows by `step` seconds (at most `extend` seconds per side) so long exposures get their
    real extent. Returns (segment, confirmed, dense frames decoded). Confirmed segments get the
    dense extent plus `pad`, expanded blur boxes and confirmed=True; unconfirmed ones keep the
    coarse extent/samples with action "keep", confirmed=False and the measured stats.
    """
    a, b = max(0.0, seg["start"]), min(dur or seg["end"], seg["end"])
    a0, b0 = a, b
    win = dense(a, b)
    edge = (max_gap + 1) / confirm_fps
    while True:
        c = confirm_window(win, classes, thresholds, min_frames, max_gap)
        if not c["confirmed"]:
            break
        grew = False
        if c["end"] >= b - edge and b < (dur or b + step) and b - b0 < extend:
            nb = min(dur or b + step, b + step)
            win += dense(b, nb)
            b, grew = nb, True
        if c["start"] <= a + edge and a > 0 and a0 - a < extend:
            na = max(0.0, a - step)
            win = dense(na, a) + win
            a, grew = na, True
        if not grew:
            break
    bt = c["best_track"]
    stats = {"frames": c["frames"], "hit_frames": c["hit_frames"], "window": [round(a, 3), round(b, 3)],
             "best_track": bt, "person_frames": c["person_frames"]}
    seg = dict(seg)
    if c["confirmed"]:
        dh = 0.5 / confirm_fps
        seg.update(start=c["start"] - dh - pad, end=c["end"] + dh + pad, confirmed=True,
                   label=", ".join(sorted({tr["class"] for tr in c["tracks"]})),
                   score=max(tr["max_score"] for tr in c["tracks"]),
                   samples=expand_samples(c["samples"], box_margin),
                   confirm=stats | {"tracks": c["tracks"]})
    else:
        run_len = bt["hits"] if bt else 0
        seg.update(action="keep", confirmed=False, confirm=stats,
                   policy_reason=(f"unconfirmed: seen in only {c['hit_frames']} of {c['frames']} nearby frames "
                                  f"(longest consistent run {run_len}, needs {min_frames})"))
    return seg, c["confirmed"], len(win)


def _letterbox(video: Path, dur: float, n: int = 12, tonemap: bool = True) -> tuple[float, float] | None:
    """One small, correctly decoded frame at n points across the film (CPU decode, a few in
    parallel) and the picture rows found in them."""
    from . import frames as fr
    times = [dur * (k + 0.5) / n if dur else 0.0 for k in range(n)]
    return picture_rows([f for f in fr.frames_at(video, times, 320, tonemap) if f is not None])


def _shot_coverage(video: Path, segments: list[dict], classes, cth, dur, width, hw, run, tonemap, log):
    from . import coverage, cutplan
    from . import frames as fr
    p = coverage.CoverageParams()
    th = cutplan.scene_threshold(fr.probe(video).transfer) * p.cut_scale
    t0 = time.time()

    def bounds(lo: float, hi: float) -> list[float]:
        return cutplan.probe_shot_bounds(str(video), (lo + hi) / 2, window=(hi - lo) / 2, threshold=th,
                                         timeout=600)

    dense = dense_provider(video, p.fps, width, hw, run, tonemap)
    out, stats = coverage.plan(segments, bounds, dense, classes, cth, dur, p, log)
    stats["elapsed_s"] = round(time.time() - t0, 2)
    print(f"[nudity-cover] {stats['segments_in']} accepted segments -> {stats['segments_out']} "
          f"covering {stats['shots']} shots ({stats['whole_frame_shots']} whole frame, {stats['bridged']} bridged) "
          f"in {stats['elapsed_s']:.0f}s", file=log, flush=True)
    return out, stats


def detect(video: str | Path, fps: float = 2.0, threshold: float = 0.45,
           classes: list[str] | None = None, include_suggestive: bool = False,
           pad: float = 0.5, merge_gap: float = 1.5, min_hits: int = 1,
           batch: int = 8, resolution: int | None = None, width: int | None = None,
           policy: str = "auto", cut_longer_than: float = 10.0,
           cut_classes: list[str] | None = None,
           log=sys.stderr, device: str = "auto", hwdecode: str | None = None,
           model: str = "auto", letterbox_crop: bool = True,
           class_thresholds: dict | None = None,
           confirm_fps: float = 12.0, confirm_min_frames: int = 5, confirm_max_gap: int = 2,
           confirm_extend: float = 10.0, confirm_max_window: float = 20.0,
           box_margin: float = 0.25, tonemap: bool = True, verify=True,
           verify_accept: float = VERIFY_ACCEPT, verify_borderline: float = VERIFY_BORDERLINE,
           shot_coverage: bool = True, span: tuple[float, float] | None = None) -> dict:
    """Sample frames at `fps`, run NudeNet, then confirm each hit with a dense local re-sample.

    model: "320n" (bundled), "640m" (separate download), "auto" (640m if present and on CUDA)
           or a path to NudeNet ONNX weights.
    letterbox_crop: crop black bars and feed the picture as a rectangular input of height
           `resolution` (default 320 for 320n, 448 for 640m) instead of padding it to a square.
    class_thresholds: per-class confirmation thresholds (default MALE_GENITALIA_EXPOSED 0.55);
           the coarse pass always uses `threshold` so nothing is dropped unseen.
    confirm_fps: dense re-sample rate around each hit (0 disables confirmation).
    confirm_min_frames / confirm_max_gap: a hit is confirmed when one class keeps a consistent
           box for >= min_frames dense frames, allowing max_gap missed frames in between.
    confirm_extend: seconds the dense window may grow on each side while a confirmed track
           touches its edge. confirm_max_window: longer coarse groups skip the dense pass and
           count as confirmed (they already persist across many sampled frames).
    Unconfirmed hits are kept as segments with action "keep" and confirmed=false.
    tonemap: tone-map HDR sources to SDR before detection (fewer false hits on costumes).
    verify: second opinion on every explicit box (True: SigLIP Verifier, False: off, or an object
           with .score(img, boxes)); segments it rejects are left out of `segments` and listed
           under `rejected`; borderline ones become review-only (see apply_verdict).
    shot_coverage: blur every accepted segment's whole shot(s), tracked densely, bridged across
           short cutaways (see coverage.py), so the blur does not flicker inside a shot.
    span: (start, end) seconds to scan instead of the whole film (development and tests).
    """
    from .whispercpp import fmt_clock
    from .devices import pick

    dev = pick(device, "onnx")
    video = Path(video)
    dur = media.duration(video)
    classes = list(classes) if classes else list(EXPLICIT) + (SUGGESTIVE if include_suggestive else [])
    cth = {"default": threshold, **(DEFAULT_CLASS_THRESHOLDS if class_thresholds is None else class_thresholds)}
    t0 = time.time()
    model_name, model_path = resolve_model(model, dev, log)
    net = NudeNetModel(model_path, dev)
    if dev == "cuda" and net.dev != "cuda":
        print("warning: NudeNet CUDA init failed; using CPU", file=sys.stderr)
        if model == "auto" and model_name == "640m":
            print("warning: 640m is too slow on CPU; using the bundled 320n model", file=log, flush=True)
            model_name, model_path = "320n", find_model("320n")
            net = NudeNetModel(model_path, "cpu")
    dev = net.dev
    if resolution is None:
        resolution = 320 if model_name == "320n" else (448 if letterbox_crop else 640)
    vw, vh = _video_dims(str(video))
    crop = _letterbox(video, dur, tonemap=tonemap) if letterbox_crop else None
    in_w, in_h = input_geometry(resolution, crop, vw, vh)
    if width is None:
        # decode straight to the model's input width (no later upscaling)
        width = in_w if crop else max(640, 2 * resolution)
    t_load = time.time() - t0
    print(f"[nudity-model] {model_name} on {dev}, input {in_w}x{in_h}, decode width {width}"
          + (f", letterbox crop rows {crop[0]:.3f}-{crop[1]:.3f}" if crop else ", no crop"), file=log, flush=True)

    verifier = None
    if verify is True:
        try:
            verifier = Verifier(dev, log)
            print(f"[nudity-verify] second opinion: SigLIP on {verifier.device}", file=log, flush=True)
        except Exception as e:  # model missing/offline: carry on without (old behaviour)
            print(f"warning: nudity second opinion unavailable ({e}); detections are not verified",
                  file=log, flush=True)
    elif verify:
        verifier = verify
    vcache: dict[tuple[float, str], float] = {}
    explicit = set(EXPLICIT)

    def run(imgs: list[np.ndarray], ts: list[float] | None = None) -> list[list[list]]:
        res = net.detect(imgs, in_w, in_h, crop, batch)
        if verifier is not None and ts is not None:
            for t, img, dets in zip(ts, imgs, res):
                boxes = sorted((d for d in dets if d[4] in explicit and d[4] in classes
                                and d[5] >= min(threshold, class_threshold(cth, d[4]))), key=lambda d: -d[5])
                boxes = boxes[:VERIFY_MAX_BOXES]
                for d, v in zip(boxes, verifier.score(img, boxes) if boxes else []):
                    key = (round(t, 3), d[4])
                    vcache[key] = max(v, vcache.get(key, 0.0))
        return res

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
        for t, res in zip(buf_t, run(buf_img, buf_t)):
            n_frames += 1
            good = [d for d in res if d[4] in classes and d[5] >= threshold]
            frames.append({"t": round(t, 3),
                           "detections": [{"class": d[4], "score": d[5]}
                                          for d in res if d[4] in classes or d[4] in SUGGESTIVE]})
            if good:
                best = max(good, key=lambda d: d[5])
                frame_hits.append({"t": t, "label": best[4], "score": best[5],
                                   "classes": sorted({d[4] for d in good}), "boxes": good})
        buf_t.clear()
        buf_img.clear()

    t1 = time.time()
    dec: dict = {}
    scan = {} if span is None else {"start": span[0], "duration": span[1] - span[0]}
    expected = int(((span[1] - span[0]) if span else dur) * fps) if dur else 0
    print(f"[nudity-start] scanning {video.name} at {fps} fps"
          + (f" (~{expected} frames, {fmt_clock(dur)})" if expected else ""), file=log, flush=True)
    last_report = time.time()
    k = 0
    for t, img in sample_frames(video, fps, width, hwdecode=hwdecode, stats=dec, tonemap=tonemap, **scan):
        if k == 0:
            print(f"[nudity-decoder] decoder={dec.get('decoder', '?')} ({dec.get('reason', '')})", file=log, flush=True)
        k += 1
        buf_t.append(t)
        buf_img.append(np.ascontiguousarray(img))
        if len(buf_img) >= batch:
            flush()
            now = time.time()
            if now - last_report >= 2.0:
                last_report = now
                print(f"[nudity-progress] {n_frames}/{expected or '?'} frames {fmt_clock(t)} / "
                      f"{fmt_clock(dur or t)} ({t:.1f}/{dur or t:.1f}s)", file=log, flush=True)
    flush()
    if dec.get("warning"):
        print(f"warning: {dec['warning']}", file=log, flush=True)
    print(f"[nudity-progress] {n_frames}/{expected or n_frames} frames {fmt_clock(dur or 0)} / "
          f"{fmt_clock(dur or 0)} ({(dur or 0):.1f}/{(dur or 0):.1f}s)", file=log, flush=True)
    elapsed = time.time() - t1

    # group hits separated by <= merge_gap into segments
    groups: list[list[dict]] = []
    for h in frame_hits:
        if groups and h["t"] - groups[-1][-1]["t"] <= merge_gap + 1e-6:
            groups[-1].append(h)
        else:
            groups.append([h])
    if min_hits > 1:
        groups = [g for g in groups if len(g) >= min_hits]

    def coarse_segment(g):
        labels = sorted({c for h in g for c in h["classes"]})
        return {
            "start": g[0]["t"] - half - pad,
            "end": g[-1]["t"] + half + pad,
            "action": "skip",
            "reason": "nudity",
            "label": ", ".join(labels),
            "score": max(h["score"] for h in g),
            "hits": len(g),
            "samples": [{"t": round(h["t"], 3), "boxes": h["boxes"]} for h in g],
        }

    # dense windows reuse the main pass's decoder decision (no re-probing per window)
    dense_hw = "cpu" if dec.get("decoder") == "cpu" else "cuda"
    dense = dense_provider(video, confirm_fps, width, dense_hw, run, tonemap) if confirm_fps else None
    t2 = time.time()
    dense_frames = 0
    confirmed: list[dict] = []
    unconfirmed: list[dict] = []
    rejected: list[dict] = []
    verdicts = {"accept": 0, "borderline": 0, "reject": 0, "unverified": 0}

    def second_opinion(seg: dict) -> dict | None:
        if verifier is None:
            return seg
        verdict, info = verify_verdict(segment_verify_scores(seg, vcache), verify_accept, verify_borderline)
        verdicts[verdict] += 1
        out = apply_verdict(seg, verdict, info, verify_accept)
        if out is None:
            rejected.append({"start": round(seg["start"], 3), "end": round(seg["end"], 3),
                             "label": seg.get("label"), "score": seg.get("score"),
                             "temporal": "confirmed" if seg.get("confirmed") is not False else "unconfirmed",
                             "verify": {"verdict": verdict, **info}})
        return out

    for gi, g in enumerate(groups):
        seg = coarse_segment(g)
        if not confirm_fps:
            seg = second_opinion(seg)
            if seg is not None:
                (confirmed if seg.get("confirmed") is not False else unconfirmed).append(seg)
            continue
        if g[-1]["t"] - g[0]["t"] > confirm_max_window:
            seg.update(confirmed=True, confirm={"skipped": f"group longer than {confirm_max_window}s "
                                                           f"({len(g)} sampled hits)"})
            seg = second_opinion(seg)
            if seg is not None:
                (confirmed if seg.get("confirmed") is not False else unconfirmed).append(seg)
            continue
        seg, ok, n = confirm_segment(seg, dense, dur, classes, cth, confirm_fps, confirm_min_frames,
                                     confirm_max_gap, confirm_extend, pad, box_margin)
        dense_frames += n
        c = seg["confirm"]
        vseg = second_opinion(seg)
        v = (vseg or {}).get("verify") or (rejected[-1]["verify"] if vseg is None else None)
        if vseg is not None:
            (confirmed if vseg.get("confirmed") is not False else unconfirmed).append(vseg)
        print(f"[nudity-confirm] {gi + 1}/{len(groups)} {fmt_clock(g[0]['t'])} "
              f"{'confirmed' if ok else 'unconfirmed'} ({c['hit_frames']}/{c['frames']} frames)"
              + (f"; second opinion {v['verdict']} ({v.get('score', 0):.2f})" if v else ""),
              file=log, flush=True)
    confirm_elapsed = time.time() - t2

    if confirm_fps or verifier is not None:
        confirmed = merge_confirmed(confirmed, merge_gap) if confirm_fps else confirmed
    for s in confirmed:
        s["samples"] = [{"t": round(x["t"], 3), "boxes": x["boxes"]} for x in s.get("samples", [])]
    confirmed = clamp(confirmed, dur)
    cover_stats = None
    if shot_coverage and confirm_fps and confirmed:
        confirmed, cover_stats = _shot_coverage(video, confirmed, classes, cth, dur, width, dense_hw, run,
                                                tonemap, log)
        confirmed = clamp(confirmed, dur)
    apply_policy(confirmed, policy, cut_longer_than, cut_classes)
    unconfirmed = clamp(unconfirmed, dur)
    for s in unconfirmed:
        s["action"] = "keep"
    segments = sorted(confirmed + unconfirmed, key=lambda s: (s["start"], s["end"]))
    return {
        "type": "nudity",
        "video": str(video),
        "duration": round(dur, 3),
        "fps": fps,
        "device": dev,
        "decoder": dec.get("decoder"),
        "decoder_reason": dec.get("reason"),
        "model": model_name,
        "input": [in_w, in_h],
        "letterbox": [round(crop[0], 4), round(crop[1], 4)] if crop else None,
        "threshold": threshold,
        "class_thresholds": {k: v for k, v in cth.items() if k != "default"},
        "classes": classes,
        "policy": {"mode": policy, "cut_longer_than": cut_longer_than,
                   "cut_classes": cut_classes if cut_classes is not None else DEFAULT_CUT_CLASSES},
        "padding": pad,
        "merge_gap": merge_gap,
        "confirm": {"fps": confirm_fps, "min_frames": confirm_min_frames, "max_gap": confirm_max_gap,
                    "extend": confirm_extend, "max_window": confirm_max_window, "box_margin": box_margin,
                    "groups": len(groups), "confirmed": len([s for s in segments if s.get("confirmed") is not False]),
                    "unconfirmed": len(unconfirmed), "dense_frames": dense_frames,
                    "elapsed_s": round(confirm_elapsed, 2)},
        "verify": None if verifier is None else {
            "model": "siglip-base-patch16-224", "device": getattr(verifier, "device", None),
            "accept": verify_accept, "borderline": verify_borderline,
            "context": list(getattr(verifier, "context", VERIFY_CONTEXT)), **verdicts,
            "boxes": getattr(verifier, "boxes", None), "elapsed_s": round(getattr(verifier, "elapsed", 0.0), 2)},
        "rejected": rejected,
        "coverage": cover_stats,
        "tonemap": bool(tonemap),
        **({"span": [span[0], span[1]]} if span else {}),
        "frames_sampled": n_frames,
        "model_load_s": round(t_load, 2),
        "elapsed_s": round(elapsed, 2),
        "segments": segments,
        "frame_detections": [f for f in frames if f["detections"]],
        "box_format": "samples[].boxes[] = [x1, y1, x2, y2, class, score], normalised 0..1",
    }
