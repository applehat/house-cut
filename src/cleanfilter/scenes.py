"""Scene-level sex-scene detection (zero-shot SigLIP on keyframes, aggregated to scene blocks).

Pipeline (see ROADMAP step 4):

1. Frames: decode only the keyframes (``-skip_frame nokey``), in parallel chunks, downscaled,
   letterbox-cropped, tone-mapped when the source is HDR, padded to a square.
2. Shots: encoders insert an extra I-frame at almost every hard cut, which breaks the regular GOP
   cadence, so a keyframe that comes earlier than the cadence is a cut (frame-accurate, free).
   Visual jumps between consecutive keyframe embeddings add cuts the encoder did not mark.
3. Zero-shot scoring: SigLIP (ONNX) image embedding vs. a list of positive prompts and neutral
   counter-prompts; softmax over all prompts; frame score = probability mass on positives.
4. Scenes: frames -> shots -> per-shot score; shots are grouped into blocks with hysteresis
   (a block opens on a strong shot and extends over neighbouring shots that stay above a lower
   threshold, bridging short gaps), then scored and snapped to shot boundaries / dialogue gaps.
5. Review segments: category "sex scene", action "cut" for strong blocks, "keep" (unconfirmed)
   for weaker ones so the reviewer can promote them.

Everything in the "pure logic" section is model-free and unit tested (tests/test_scenes.py).
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CATEGORY = "sex scene"

# ------------------------------------------------------------------ model
MODEL_NAME = "siglip-base-patch16-224"
MODEL_REPO = "Xenova/siglip-base-patch16-224"  # ONNX export of google/siglip-base-patch16-224 (Apache-2.0)
MODEL_REVISION = "4649052661e53c7000355844105f8a1792088239"
MODEL_FILES = {  # local name -> path in the repo
    "vision_model.onnx": "onnx/vision_model.onnx",
    "text_model.onnx": "onnx/text_model.onnx",
    "tokenizer.json": "tokenizer.json",
}
# The split ONNX export drops SigLIP's learned temperature; logits = scale * cos + bias.
# The bias is irrelevant for a softmax across prompts, the scale is not.
LOGIT_SCALE = math.exp(4.764997)
IMAGE_SIZE = 224
TEXT_LEN = 64


class Ticker:
    """Rate limiter for progress lines (at most one per `every` seconds)."""

    def __init__(self, every: float = 2.0):
        self.every, self.last = every, 0.0

    def due(self) -> bool:
        now = time.monotonic()
        if now - self.last >= self.every:
            self.last = now
            return True
        return False


def progress_line(n: int, total: int, pos: float, dur: float) -> str:
    """'[scenes-progress] <n>/<total> frames <pos> / <dur> (<pos>s/<dur>s)' (parsed by jobs.py).
    total is an estimate while decoding is still running."""
    from .whispercpp import fmt_clock
    return (f"[scenes-progress] {n}/{max(n, total)} frames {fmt_clock(pos)} / {fmt_clock(dur)} "
            f"({pos:.1f}/{dur:.1f}s)")


def models_dir() -> Path:
    from .whispercpp import models_dir as _md
    return _md()


def model_dir(name: str = MODEL_NAME) -> Path:
    return models_dir() / name


def ensure_model(log=sys.stderr) -> Path:
    """Download the SigLIP ONNX files on first use (into <models dir>/siglip-base-patch16-224)."""
    d = model_dir()
    d.mkdir(parents=True, exist_ok=True)
    for local, remote in MODEL_FILES.items():
        dst = d / local
        if dst.exists() and dst.stat().st_size > 0:
            continue
        url = f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{remote}"
        print(f"[scenes] downloading model {local} from {url}", file=log, flush=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        tick = Ticker()
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            done = 0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if total and tick.due():
                    print(f"[scenes] downloading model {local}: {100 * done // total}% "
                          f"({done >> 20}/{total >> 20} MB)", file=log, flush=True)
        tmp.replace(dst)
    return d


class UnigramTokenizer:
    """Minimal SentencePiece-Unigram tokenizer for SigLIP's tokenizer.json (no extra dependency).

    Mirrors the HF SiglipTokenizer for plain prompts: lowercase, strip punctuation, collapse
    spaces, Metaspace (``\u2581`` before every word), Viterbi over piece log-probs, append ``</s>``,
    pad with ``</s>`` to 64 tokens (SigLIP was trained with max-length padding).
    """

    def __init__(self, path: str | Path):
        j = json.loads(Path(path).read_text(encoding="utf-8"))
        vocab = j["model"]["vocab"]
        self.pieces = {p: (i, float(s)) for i, (p, s) in enumerate(vocab)}
        self.unk = int(j["model"].get("unk_id") or 2)
        self.eos = self.pieces.get("</s>", (1, 0.0))[0]
        self.maxlen = max(len(p) for p in self.pieces)

    @staticmethod
    def canonicalize(text: str) -> str:
        text = re.sub(r"[^\w\s]", "", text.lower())
        return " ".join(text.split())

    def _word(self, w: str) -> list[int]:
        n = len(w)
        best = [(-1e18, -1, -1)] * (n + 1)  # (score, prev, id)
        best[0] = (0.0, -1, -1)
        for i in range(n):
            if best[i][0] <= -1e17:
                continue
            matched = False
            for j in range(i + 1, min(n, i + self.maxlen) + 1):
                p = self.pieces.get(w[i:j])
                if p is None:
                    continue
                matched = True
                sc = best[i][0] + p[1]
                if sc > best[j][0]:
                    best[j] = (sc, i, p[0])
            if not matched and best[i + 1][0] < best[i][0] - 100:
                best[i + 1] = (best[i][0] - 100, i, self.unk)
        ids, k = [], n
        while k > 0:
            _, prev, tid = best[k]
            ids.append(tid)
            k = prev
        return ids[::-1]

    def encode(self, text: str, length: int = TEXT_LEN) -> list[int]:
        ids: list[int] = []
        for w in self.canonicalize(text).split(" "):
            if w:
                ids.extend(self._word("\u2581" + w))
        ids = ids[: length - 1] + [self.eos]
        return ids + [self.eos] * (length - len(ids))


def _providers(device: str) -> list[str]:
    import onnxruntime as ort
    if device != "cpu":
        from . import devices
        devices.preload_onnx_dlls()
    avail = ort.get_available_providers()
    if device != "cpu" and "CUDAExecutionProvider" in avail:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


class SigLIP:
    def __init__(self, directory: str | Path, device: str = "auto", threads: int = 0):
        import onnxruntime as ort
        d = Path(directory)
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        prov = _providers(device)
        self.vision = ort.InferenceSession(str(d / "vision_model.onnx"), so, providers=prov)
        self._text_path = d / "text_model.onnx"
        self._text = None
        self._so, self._prov = so, prov
        self.tok = UnigramTokenizer(d / "tokenizer.json")
        self.device = "cuda" if "CUDAExecutionProvider" in self.vision.get_providers() else "cpu"

    def encode_text(self, prompts: list[str]) -> np.ndarray:
        import onnxruntime as ort
        if self._text is None:
            self._text = ort.InferenceSession(str(self._text_path), self._so, providers=self._prov)
        ids = np.array([self.tok.encode(p) for p in prompts], dtype=np.int64)
        out = self._text.run(["pooler_output"], {"input_ids": ids})[0]
        self._text = None  # free ~450 MB; prompts are encoded once per run
        return _l2(out)

    def encode_images(self, frames: np.ndarray, batch: int = 32) -> np.ndarray:
        """frames: uint8 (N, 224, 224, 3) RGB -> L2-normalised embeddings (N, 768)."""
        outs = []
        for i in range(0, len(frames), batch):
            x = frames[i:i + batch].astype(np.float32) / 127.5 - 1.0  # (x/255 - 0.5) / 0.5
            x = np.ascontiguousarray(x.transpose(0, 3, 1, 2))
            outs.append(self.vision.run(["pooler_output"], {"pixel_values": x})[0])
        return _l2(np.concatenate(outs) if outs else np.zeros((0, 768), np.float32))


def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


# ------------------------------------------------------------------ prompts (editable config)
DEFAULT_PROMPTS = """\
# Prompts for sex-scene detection (zero-shot image-text model).
# Lines under [positive] describe what should be skipped; lines under [neutral] are
# counter-prompts that compete with them, so frames that merely look similar (people in bed
# with clothes on, kissing, skin in a fight scene...) score low. A frame's score is the share
# of probability that lands on positive prompts. Add a neutral prompt when something scores
# high wrongly; add a positive prompt for content that is missed.
[positive]
people having sex
a naked couple having sex in bed
a couple making love
a fully naked person
a naked woman
a topless woman
a woman dancing topless in a strip club
a couple undressing each other
a naked man and a naked woman embracing

[neutral]
a couple fully clothed in bed
a person sleeping in bed with clothes on
people kissing with clothes on
a couple hugging with clothes on
people talking in a room
people talking in a bar
a man without a shirt
a shirtless man fighting
a man in a red superhero costume
a fight scene
a car chase
an explosion
a woman in a dress
a woman in lingerie
people dancing in a nightclub
a man in a hospital bed
a close-up of a face
a city street at night
end credits scrolling text
a film title card
white text on a black background
a cartoon drawing
a dark blurry image
"""


def default_prompts_path() -> Path:
    from .cli import config_dir
    return config_dir() / "scene-prompts.txt"


def parse_prompts(text: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {"positive": [], "neutral": []}
    sect = "positive"
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        m = re.fullmatch(r"\[(\w+)\]", line)
        if m:
            sect = m.group(1).lower()
            out.setdefault(sect, [])
            continue
        if line not in out[sect]:
            out[sect].append(line)
    return out


def load_prompts(path: str | Path | None = None, create: bool = True) -> tuple[dict[str, list[str]], str]:
    """Prompt sets from the config dir (written there with the defaults on first use)."""
    p = Path(path) if path else default_prompts_path()
    if p.exists():
        pr = parse_prompts(p.read_text(encoding="utf-8"))
        if pr.get("positive") and pr.get("neutral"):
            return pr, str(p)
    elif create and not path:
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(DEFAULT_PROMPTS, encoding="utf-8")
            return parse_prompts(DEFAULT_PROMPTS), str(p)
        except OSError:
            pass
    return parse_prompts(DEFAULT_PROMPTS), "built-in"


# ------------------------------------------------------------------ video I/O
def _probe_video(video: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,color_transfer,sample_aspect_ratio", "-of", "json", str(video)],
        check=True, capture_output=True, text=True).stdout
    return (json.loads(out).get("streams") or [{}])[0]


TONEMAP = ("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=tonemap=hable:desat=0,"
           "zscale=t=bt709:m=bt709:r=tv,")


def _is_hdr(info: dict) -> bool:
    return info.get("color_transfer") in ("smpte2084", "arib-std-b67")


def letterbox_rows(frames: np.ndarray, thresh: int = 18) -> tuple[float, float]:
    """Fraction of the height that is black bar at the top and bottom, from sample frames.

    A row counts as bar when it is dark in (nearly) every sample frame. Pure function."""
    if len(frames) == 0:
        return 0.0, 0.0
    rowmax = np.percentile(frames.max(axis=(2, 3)), 90, axis=0)  # (H,) per-row brightness
    h = len(rowmax)
    top = 0
    while top < h // 3 and rowmax[top] < thresh:
        top += 1
    bot = 0
    while bot < h // 3 and rowmax[h - 1 - bot] < thresh:
        bot += 1
    return top / h, bot / h


def detect_crop(video: Path, duration: float, info: dict, samples: int = 12) -> tuple[int, int, int, int] | None:
    """(w, h, x, y) crop that removes baked-in letterbox bars, or None. Uses a few tone-mapped
    keyframes spread over the film (ffmpeg's cropdetect misjudges PQ black levels)."""
    w0, h0 = int(info.get("width") or 0), int(info.get("height") or 0)
    if not w0 or not h0:
        return None
    vf = "scale=480:-2" + ("," + TONEMAP.rstrip(",") if _is_hdr(info) else "") + ",format=gray"
    hh = int(round(h0 * 480 / w0 / 2) * 2)
    frames = []
    for k in range(samples):
        t = duration * (0.1 + 0.8 * k / max(1, samples - 1))
        p = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-skip_frame", "nokey", "-ss", f"{t:.2f}",
                            "-i", str(video), "-frames:v", "1", "-vf", vf, "-f", "rawvideo", "-"],
                           capture_output=True)
        if len(p.stdout) == 480 * hh:
            frames.append(np.frombuffer(p.stdout, np.uint8).reshape(hh, 480, 1))
    if len(frames) < 4:
        return None
    top, bot = letterbox_rows(np.stack(frames))
    if top + bot < 0.04:
        return None
    y = int(top * h0) // 2 * 2
    h = (h0 - y - int(bot * h0)) // 2 * 2
    return (w0, h, 0, y)


def _frame_filter(info: dict, size: int = IMAGE_SIZE, crop: tuple[int, int, int, int] | None = None) -> str:
    # Crop baked-in bars, downscale first (cheap), tone-map HDR at the small size, then pad to a
    # square (no centre crop: the edges of a wide frame often hold the subject).
    vf = f"crop={crop[0]}:{crop[1]}:{crop[2]}:{crop[3]}," if crop else ""
    vf += f"scale={size}:{size}:force_original_aspect_ratio=decrease:flags=bilinear,"
    if _is_hdr(info):
        vf += TONEMAP
    vf += f"format=rgb24,pad={size}:{size}:(ow-iw)/2:(oh-ih)/2:black,showinfo"
    return vf


def _container_start(video: Path) -> float:
    """Container start_time in seconds (a Blu-ray .m2ts starts at 600 s). `-copyts` keeps it in
    the frame times, so it has to be subtracted to get times on the film's own timeline."""
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=start_time", "-of", "json",
                              str(video)], check=True, capture_output=True, text=True).stdout
        return float((json.loads(out).get("format") or {}).get("start_time") or 0.0)
    except Exception:
        return 0.0


def _decode_chunk(video: Path, vf: str, start: float, end: float, size: int,
                  t0: float = 0.0) -> tuple[list[float], np.ndarray]:
    seek = ["-ss", f"{max(0.0, start - 0.05):.3f}"] if start > 0 else []
    cmd = ["ffmpeg", "-nostdin", "-v", "info", "-skip_frame", "nokey", *seek, "-copyts", "-i", str(video),
           "-map", "0:v:0", "-vf", vf, "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    if end:
        cmd[cmd.index("-i") + 2:cmd.index("-i") + 2] = ["-to", f"{end + t0:.3f}"]  # output option: compared with the copied (offset) timestamps
    p = subprocess.run(cmd, capture_output=True)
    pts = [float(x) - t0 for x in re.findall(rb"pts_time:\s*([0-9.]+)", p.stderr)]
    fr = np.frombuffer(p.stdout, np.uint8)
    n = len(fr) // (size * size * 3)
    fr = fr[: n * size * size * 3].reshape(n, size, size, 3)
    k = min(n, len(pts))
    if p.returncode != 0 and k == 0:
        raise RuntimeError(f"ffmpeg keyframe decode failed: {p.stderr.decode('utf-8', 'replace')[-300:]}")
    return pts[:k], fr[:k]


def iter_keyframe_chunks(video: Path, duration: float, workers: int = 0, size: int = IMAGE_SIZE,
                         chunk_s: float = 300.0, crop="auto"):
    """Decode every keyframe (letterbox-cropped, downscaled, tone-mapped, padded square) with
    several ffmpeg processes over separate time ranges (keyframe-only decoding barely uses frame
    threads, so parallel processes are what make it fast). Yields (times, frames uint8
    (n, size, size, 3)) per chunk in time order, so the caller can run inference on one chunk
    while later chunks are still decoding."""
    info = _probe_video(video)
    if crop == "auto":
        crop = detect_crop(video, duration, info)
    vf = _frame_filter(info, size, crop)
    t0 = _container_start(video)
    workers = workers or max(1, min(8, (os.cpu_count() or 2) // 2))
    edges = list(np.arange(0.0, duration, chunk_s)) + [duration + 1.0]
    jobs = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]
    last = -1.0
    with ThreadPoolExecutor(workers) as ex:
        for (a, b), (pts, fr) in zip(jobs, ex.map(lambda ab: _decode_chunk(video, vf, ab[0], ab[1], size, t0), jobs)):
            keep = [i for i, t in enumerate(pts) if a - 1e-3 <= t < b - 1e-3 and t > last + 1e-3]
            if keep:
                last = pts[keep[-1]]
                yield np.array([pts[i] for i in keep]), fr[keep]


def decode_keyframes(video: Path, duration: float, **kw) -> tuple[np.ndarray, np.ndarray]:
    """All keyframes at once (see iter_keyframe_chunks)."""
    parts = list(iter_keyframe_chunks(video, duration, **kw))
    if not parts:
        return np.zeros(0), np.zeros((0, IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8)
    return np.concatenate([t for t, _ in parts]), np.concatenate([f for _, f in parts])


# ------------------------------------------------------------------ pure logic (unit tested)
def cuts_from_keyframes(kf: np.ndarray, gop: float | None = None, tol: float = 0.02) -> np.ndarray:
    """Keyframes that arrive earlier than the regular GOP cadence = encoder-inserted at a cut.

    gop: the regular keyframe interval (default: the most common interval). Returns cut times.
    If the stream has no regular cadence (every interval differs) nothing is returned."""
    kf = np.asarray(kf, dtype=np.float64)
    if len(kf) < 3:
        return np.zeros(0)
    d = np.diff(kf)
    if gop is None:
        vals, counts = np.unique(np.round(d, 2), return_counts=True)
        if counts.max() < 0.2 * len(d):
            return np.zeros(0)
        gop = float(vals[counts.argmax()])
    return kf[1:][d < gop - tol]


def visual_cuts(times: np.ndarray, emb: np.ndarray, sim_thresh: float = 0.80,
                min_gap: float = 0.3) -> np.ndarray:
    """Cuts between consecutive sampled frames whose embeddings are dissimilar (cosine < thresh).

    Only knows the cut lies between two samples; returns the later sample time."""
    if len(times) < 2:
        return np.zeros(0)
    sim = np.einsum("ij,ij->i", emb[1:], emb[:-1])
    t = np.asarray(times)[1:][(sim < sim_thresh) & (np.diff(times) > min_gap)]
    return t


def build_shots(cuts, duration: float, min_len: float = 0.2) -> list[tuple[float, float]]:
    """Shot intervals [start, end) from cut times; cuts closer than min_len are merged."""
    pts = sorted(float(c) for c in cuts if 0.0 < float(c) < duration)
    bounds = [0.0]
    for c in pts:
        if c - bounds[-1] >= min_len:
            bounds.append(c)
    if duration - bounds[-1] < min_len and len(bounds) > 1:
        bounds.pop()
    bounds.append(float(duration))
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]


def shot_scores(shots: list[tuple[float, float]], times: np.ndarray, scores: np.ndarray,
                top_k: int = 1) -> np.ndarray:
    """Per-shot score = mean of the top_k frame scores inside the shot (default: the max; on
    Deadpool, explicit shots often have one clear frame among dark/blurred ones, and single-frame
    flukes are handled by the block confidence, which counts positive shots). Shots without a sampled
    frame get NaN (unknown); callers treat NaN as 'no evidence either way'."""
    times = np.asarray(times)
    scores = np.asarray(scores)
    out = np.full(len(shots), np.nan)
    idx = np.searchsorted(times, [a for a, _ in shots], side="left")
    for i, (a, b) in enumerate(shots):
        j = idx[i]
        k = j
        while k < len(times) and times[k] < b:
            k += 1
        if k > j:
            v = np.sort(scores[j:k])[::-1][:top_k]
            out[i] = float(v.mean())
    return out


@dataclass
class Block:
    first: int  # shot index range [first, last]
    last: int
    start: float
    end: float
    seeds: int = 0  # shots >= high (weak evidence: forms blocks for review)
    pos_frames: int = 0  # sampled frames >= high
    strong: int = 0  # shots with a frame >= strong (counts toward a cut)
    strong_frames: int = 0  # sampled frames >= strong
    frames: int = 0
    mean: float = 0.0
    peak: float = 0.0
    confidence: float = 0.0
    cues: dict = field(default_factory=dict)


def hysteresis_blocks(shots: list[tuple[float, float]], sscore: np.ndarray, high: float = 0.5,
                      low: float = 0.2, bridge: float = 10.0) -> list[tuple[int, int]]:
    """Group shots into blocks: a block starts at a shot >= high, grows over neighbours >= low
    (NaN shots count as low-but-passable when they sit between passing shots), and two blocks
    are joined when the shots between them last <= bridge seconds. Returns shot index ranges."""
    n = len(shots)
    s = np.asarray(sscore, dtype=float)
    ok = (s >= low) | np.isnan(s)
    seeds = [i for i in range(n) if not np.isnan(s[i]) and s[i] >= high]
    blocks: list[list[int]] = []
    for i in seeds:
        if blocks and blocks[-1][0] <= i <= blocks[-1][1]:
            continue
        a = i
        while a - 1 >= 0 and ok[a - 1]:
            a -= 1
        b = i
        while b + 1 < n and ok[b + 1]:
            b += 1
        # trim NaN shots at the edges (no evidence they belong)
        while a < i and np.isnan(s[a]):
            a += 1
        while b > i and np.isnan(s[b]):
            b -= 1
        if blocks and shots[a][0] - shots[blocks[-1][1]][1] <= bridge:
            blocks[-1][1] = max(blocks[-1][1], b)
        elif blocks and a <= blocks[-1][1]:
            blocks[-1][1] = max(blocks[-1][1], b)
        else:
            blocks.append([a, b])
    # bridge pass (blocks found from separate seeds may still be close)
    merged: list[list[int]] = []
    for a, b in blocks:
        if merged and shots[a][0] - shots[merged[-1][1]][1] <= bridge:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def score_block(first: int, last: int, shots, sscore, times, scores, high: float,
                strong: float = 0.8) -> Block:
    a, b = shots[first][0], shots[last][1]
    times = np.asarray(times)
    m = (times >= a) & (times < b)
    fs = np.asarray(scores)[m]
    ss = np.asarray(sscore[first:last + 1], dtype=float)
    blk = Block(first, last, a, b)
    blk.frames = int(m.sum())
    blk.pos_frames = int((fs >= high).sum())
    blk.seeds = int(np.nansum(ss >= high))
    blk.strong = int(np.nansum(ss >= strong))
    blk.strong_frames = int((fs >= strong).sum())
    blk.mean = float(fs.mean()) if len(fs) else 0.0
    blk.peak = float(fs.max()) if len(fs) else 0.0
    return blk


REVIEW_CAP = 0.55  # confidence ceiling for blocks without strong evidence (below cut_threshold)


def cut_eligible(blk: Block, min_strong_shots: int = 2, min_peak: float = 0.9) -> bool:
    """Strong evidence needed before a block may be suggested as a cut: at least
    `min_strong_shots` distinct shots with a frame >= the strong bar (0.8) and a peak frame
    >= `min_peak`.

    Chosen on Deadpool. True scenes: montage 10 strong shots / peak 0.98, strip club 4 / 0.99.
    Every false or merely suggestive block has at most 1 strong shot and peaks at <= 0.89. Frames
    near 0.5 sit on the steep part of the softmax and moved by up to 0.15 between the laptop and
    the server (different decode/tone-map pixels), while frames >= 0.8 moved by <= 0.02, so
    weak frames are allowed to form a block for review but never to make it a cut."""
    return blk.strong >= min_strong_shots and blk.peak >= min_peak


def block_confidence(blk: Block, nudenet_hits: int = 0, sound_tags: int = 0,
                     min_strong_shots: int = 2, min_peak: float = 0.9) -> float:
    """Combine evidence into 0..1.

    * Cut-eligible blocks (see cut_eligible): 0.7 + 0.1 per strong shot, so 2 strong shots give
      0.9 and 3 or more give 1.0.
    * Other blocks get a review score from the weak evidence (distinct shots >= 0.5, frames
      >= 0.5, peak), capped at REVIEW_CAP (below the default cut threshold) even after cues, so
      jitter around 0.5 or a stray NudeNet hit can never turn them into cuts.
    Weak cues measured on Deadpool, added in both cases:
    * NudeNet hits inside the block (2 in the strip club, 1 in the montage, 1 in a false alarm)
    * SDH sound tags such as "(Moaning)" (only ever in the montage; only SDH tracks have them)
    """
    cues = 0.05 * min(2, nudenet_hits) + 0.1 * min(2, sound_tags)
    if cut_eligible(blk, min_strong_shots, min_peak):
        conf = 0.7 + 0.1 * blk.strong + cues
    else:
        seed_term = 1.0 - math.exp(-blk.seeds / 2.0)
        frame_term = 1.0 - math.exp(-blk.pos_frames / 6.0)
        weak = 0.55 * seed_term + 0.25 * frame_term + 0.2 * min(1.0, blk.peak)
        if blk.seeds < 2:
            weak = min(weak, REVIEW_CAP)
        conf = min(REVIEW_CAP, weak + cues)
    return round(max(0.0, min(1.0, conf)), 3)


def pad_edges(start: float, end: float, bounds: list[float], pad: float = 2.0) -> tuple[float, float]:
    """Grow a block outward to the furthest shot boundary within `pad` seconds on each side,
    so very short neighbouring shots (flash frames, a 1-s insert) go with the block."""
    a = min([b for b in bounds if start - pad <= b <= start] or [start])
    z = max([b for b in bounds if end <= b <= end + pad] or [end])
    return a, z


def snap_time(t: float, shot_bounds: list[float], speech: list[tuple[float, float]], window: float = 1.5,
              prefer: str = "earlier") -> float:
    """Move a block edge so it does not split a line of dialogue.

    t is already on a shot boundary. If t falls inside a speech interval, try other shot
    boundaries up to `window` seconds outside the block (earlier for a start, later for an end)
    that are clear of speech, closest first; then speech-gap edges in the same direction. The
    block only ever grows, so snapping never exposes flagged content. Else keep t."""
    def in_speech(x: float) -> bool:
        return any(a + 0.05 < x < b - 0.05 for a, b in speech)
    if not in_speech(t):
        return t
    sign = -1 if prefer == "earlier" else 1

    def pick(cands: list[float]) -> float | None:
        cands = [c for c in cands if sign * (c - t) >= 0]
        return min(cands, key=lambda c: abs(c - t)) if cands else None
    c = pick([c for c in shot_bounds if abs(c - t) <= window and not in_speech(c)])
    if c is not None:
        return c
    edges = [e for a, b in speech for e in (a, b) if abs(e - t) <= window and not in_speech(e)]
    c = pick(edges)
    return t if c is None else c


def speech_intervals(words: list[dict] | None = None, cues: list | None = None, join_gap: float = 0.25) -> list[tuple[float, float]]:
    """Merged speech intervals from whisper word timings and/or subtitle cues."""
    iv = []
    for w in words or []:
        iv.append((float(w["start"]), float(w["end"])))
    for c in cues or []:
        if isinstance(c, dict):
            iv.append((float(c["start"]), float(c["end"])))
        else:
            iv.append((float(c[0]), float(c[1])))
    iv.sort()
    out: list[list[float]] = []
    for a, b in iv:
        if out and a <= out[-1][1] + join_gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def to_segments(blocks: list[dict], cut_threshold: float = 0.6, review_threshold: float = 0.3) -> list[dict]:
    """Blocks -> review segments. Strong blocks are suggested cuts; weaker ones are emitted as
    unconfirmed "keep" so a reviewer can promote them; very weak ones are dropped."""
    out = []
    for b in blocks:
        conf = float(b["confidence"])
        if conf < review_threshold:
            continue
        act = "cut" if conf >= cut_threshold else "keep"
        seg = {"start": round(float(b["start"]), 3), "end": round(float(b["end"]), 3),
               "action": act, "suggested_action": act, "category": CATEGORY,
               "confidence": round(conf, 3), "reason": b.get("reason", ""),
               "label": "sex scene" if act == "cut" else "possible sex scene",
               "samples": [{"t": round(float(s["t"]), 3), "score": round(float(s["score"]), 3), "boxes": []}
                           for s in b.get("samples", [])]}
        if act == "keep":
            seg["confirmed"] = False
        out.append(seg)
    return out


def merge_into_review(doc: dict, segs: list[dict], info: dict | None = None) -> dict:
    """Add scene segments to a review document, keep time order and renumber ids."""
    allsegs = list(doc.get("segments", [])) + [dict(s) for s in segs]
    allsegs.sort(key=lambda s: (float(s["start"]), float(s["end"])))
    for i, s in enumerate(allsegs, 1):
        s["id"] = f"s{i:04d}"
    order = ["id", "start", "end", "action", "suggested_action", "category", "confidence", "reason",
             "label", "tier", "confirmed", "samples"]
    doc["segments"] = [{k: s[k] for k in order if k in s} | {k: v for k, v in s.items() if k not in order}
                       for s in allsegs]
    if info is not None:
        doc.setdefault("analysis", {})["scenes"] = info
    return doc


def frame_scores(img_emb: np.ndarray, txt_emb: np.ndarray, n_pos: int, scale: float = LOGIT_SCALE) -> np.ndarray:
    """Softmax over all prompts (positives first); score = probability mass on the positives."""
    lg = scale * img_emb @ txt_emb.T
    lg -= lg.max(axis=1, keepdims=True)
    p = np.exp(lg)
    p /= p.sum(axis=1, keepdims=True)
    return p[:, :n_pos].sum(axis=1)


SOUND_TAG = re.compile(r"[\(\[][^\)\]]*\b(moan\w*|pant\w*|orgasm\w*)\b[^\)\]]*[\)\]]", re.I)

DEFAULTS = {
    "high": 0.5,  # frame/shot score that counts as (weak) positive: forms blocks for review
    "strong": 0.8,  # frame/shot score that counts as strong evidence
    "min_strong_shots": 2,  # a cut needs this many strong shots ...
    "min_peak": 0.9,  # ... and a frame at least this high
    "low": 0.15,  # neighbouring shots at or above this join a block
    "bridge": 20.0,  # join positive blocks separated by at most this many seconds
    "pad": 2.0,  # absorb short neighbouring shots within this many seconds
    "snap_window": 1.5,  # move edges out of dialogue when a gap is this close
    "cut_threshold": 0.6,  # blocks at or above -> suggested cut
    "review_threshold": 0.4,  # blocks at or above (but below cut) -> unconfirmed keep
}


def find_blocks(times, scores, cuts, duration: float, speech=None, sound_cues=None, nudity=None,
                **params) -> tuple[list[dict], dict]:
    """Model-free part of the pipeline: frame scores -> scene blocks with confidence/reason.

    times/scores: scored frames; cuts: shot cut times; speech: [(a, b)] dialogue intervals;
    sound_cues: [(t, text)] subtitle sound tags; nudity: NudeNet segments (start/end/label)."""
    p = DEFAULTS | params
    times = np.asarray(times, dtype=float)
    scores = np.asarray(scores, dtype=float)
    shots = build_shots(cuts, duration)
    bounds = sorted({a for a, _ in shots} | {duration})
    ss = shot_scores(shots, times, scores)
    out = []
    for first, last in hysteresis_blocks(shots, ss, p["high"], p["low"], p["bridge"]):
        blk = score_block(first, last, shots, ss, times, scores, p["high"], p["strong"])
        a, z = pad_edges(blk.start, blk.end, bounds, p["pad"])
        if speech:
            a = snap_time(a, bounds, speech, p["snap_window"], "earlier")
            z = snap_time(z, bounds, speech, p["snap_window"], "later")
        near = [s for s in (nudity or []) if s["start"] < z and s["end"] > a]
        nn = [s for s in near if s.get("confirmed") is not False]  # unconfirmed hits: reason only
        tags = [txt for t, txt in (sound_cues or []) if a <= t <= z]
        conf = block_confidence(blk, len(nn), len(tags), int(p["min_strong_shots"]), p["min_peak"])
        eligible = cut_eligible(blk, int(p["min_strong_shots"]), p["min_peak"])
        m = (times >= blk.start) & (times < blk.end)
        idx = np.where(m)[0]
        top = idx[np.argsort(-scores[idx])][:4] if len(idx) else []
        samples = sorted(({"t": float(times[i]), "score": float(scores[i])} for i in top), key=lambda d: d["t"])
        why = [f"{blk.strong} of {last - first + 1} shots clearly look sexual/nude to the image model "
               f"(frame >= {p['strong']}), {blk.seeds} at least weakly (>= {p['high']}); "
               f"{blk.pos_frames}/{blk.frames} sampled frames >= {p['high']}, peak {blk.peak:.2f}"]
        if not eligible:
            need = []
            if blk.strong < p["min_strong_shots"]:
                need.append(f"{int(p['min_strong_shots'])} clear shots")
            if blk.peak < p["min_peak"]:
                need.append(f"a frame >= {p['min_peak']}")
            why.append("weak evidence (a cut needs " + " and ".join(need) + "), so offered for review only")
        if near:
            why.append(f"{len(nn)} NudeNet hit(s)" + (f" (+{len(near) - len(nn)} unconfirmed)" if len(near) > len(nn) else "")
                       + ": " + ", ".join(sorted({str(s.get('label', '?')) for s in near})))
        if tags:
            why.append("subtitle sound cues: " + ", ".join(sorted(set(tags))))
        out.append({"start": round(a, 3), "end": round(z, 3), "confidence": conf, "reason": "; ".join(why),
                    "samples": samples, "shots": last - first + 1, "positive_shots": blk.seeds,
                    "strong_shots": blk.strong, "cut_eligible": eligible,
                    "positive_frames": blk.pos_frames, "frames": blk.frames, "peak": round(blk.peak, 3),
                    "nudenet_hits": len(nn), "sound_cues": len(tags)})
    stats = {"shots": len(shots), "frames_scored": int(len(times)),
             "frames_positive": int((scores >= p["high"]).sum()), "blocks": len(out)}
    return out, stats


def _subtitle_sources(video: Path) -> list[dict]:
    """English (or any, if none) text subtitle tracks, embedded and sidecar, as
    [{"origin", "title", "forced", "cues"}]. All embedded tracks come out of ONE ffmpeg pass
    (each pass reads the whole file, which is minutes on a NAS for a 4K remux)."""
    import tempfile
    from . import media
    from .profanity import TEXT_SUB_CODECS
    from .subtitles import find_sidecars, parse_cues
    out = []
    try:
        subs = [x for x in media.streams(video, "subtitle") if x.get("codec_name") in TEXT_SUB_CODECS]
    except Exception:
        subs = []
    eng = [x for x in subs if (x.get("tags", {}).get("language") or "").lower() in ("eng", "en", "")]
    subs = eng or subs
    if subs:
        with tempfile.TemporaryDirectory() as td:
            cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(video)]
            for x in subs:
                cmd += ["-map", f"0:{x['index']}", "-c:s", "srt", str(Path(td) / f"{x['index']}.srt")]
            subprocess.run(cmd, capture_output=True)
            for x in subs:
                f = Path(td) / f"{x['index']}.srt"
                if f.exists():
                    tags = x.get("tags", {})
                    out.append({"origin": f"embedded:{x['index']}", "title": tags.get("title"),
                                "forced": bool(x.get("disposition", {}).get("forced"))
                                or "forced" in str(tags.get("title") or "").lower(),
                                "cues": parse_cues(f.read_text(encoding="utf-8", errors="replace"))})
    try:
        side = find_sidecars(video)
    except OSError:
        side = []
    for f, lang in side:
        if lang in (None, "en", "eng", "english"):
            out.append({"origin": f"sidecar:{f.name}", "title": None, "forced": "forced" in f.name.lower(),
                        "cues": parse_cues(f.read_text(encoding="utf-8", errors="replace"))})
    return out


def subtitle_cues(sources: list[dict]) -> tuple[list[tuple[float, float]], list[tuple[float, str]]]:
    """(dialogue intervals from the fullest non-forced track, SDH sound tags from all tracks).
    Pure function over parsed subtitle sources."""
    full = [s for s in sources if not s.get("forced")] or sources
    speech = []
    if full:
        src = max(full, key=lambda s: len(s["cues"]))
        speech = [(c["start"], c["end"]) for c in src["cues"]
                  if re.sub(r"[\(\[][^\)\]]*[\)\]]", "", c["text"]).strip()]
    tags = sorted({(c["start"], m.group(0).strip()) for s in full for c in s["cues"]
                   for m in SOUND_TAG.finditer(c["text"])})
    return speech, tags


def detect(video: str | Path, words: list[dict] | None = None, nudity_segments: list[dict] | None = None,
           device: str = "auto", prompts: str | Path | None = None, workers: int = 0,
           log=sys.stderr, cache: dict | None = None, **params) -> dict:
    """Run the full pipeline on a video. words: whisper word timings (for dialogue-gap snapping;
    subtitles are used when absent). nudity_segments: NudeNet segments, used as a weak cue.
    Returns {"segments": review segments, "blocks": all candidate blocks, "info": settings+timings}."""
    from . import media
    from .devices import pick
    from .whispercpp import fmt_clock
    p = DEFAULTS | params
    video = Path(video)
    t_all = time.time()
    timings = {}
    duration = media.duration(video)

    t0 = time.time()
    print("[scenes] loading model", file=log, flush=True)
    pr, prompts_src = load_prompts(prompts)
    dev = pick(device, "onnx")
    model = SigLIP(ensure_model(log), dev)
    txt = model.encode_text(pr["positive"] + pr["neutral"])
    timings["model_load_s"] = round(time.time() - t0, 2)

    # Decode keyframes in parallel chunks and embed each chunk as soon as it is ready (CPU decode
    # overlaps GPU inference; only one chunk of frames is held at a time). Every keyframe is
    # scored: scoring only shot starts + one frame per 2 s halved the work but lost a topless
    # shot in the Deadpool test. The keyframe timestamps double as the keyframe list for cut
    # detection, so the file is read only once.
    t0 = time.time()
    print(f"[scenes] decoding keyframes of {fmt_clock(duration)}", file=log, flush=True)
    tlist, elist = [], []
    tick = Ticker()
    n = 0
    for ct, cf in iter_keyframe_chunks(video, duration, workers=workers):
        if not tlist:
            print(f"[scenes] scoring frames on {model.device}", file=log, flush=True)
        tlist.append(ct)
        parts = []
        for i in range(0, len(cf), 32):
            parts.append(model.encode_images(cf[i:i + 32]))
            n += len(cf[i:i + 32])
            pos = float(ct[min(len(ct) - 1, i + 31)])
            if tick.due():
                est = int(round(n / pos * duration)) if pos > 0 else n
                print(progress_line(n, est, pos, duration), file=log, flush=True)
        elist.append(np.concatenate(parts))
    times = np.concatenate(tlist) if tlist else np.zeros(0)
    emb = np.concatenate(elist) if elist else np.zeros((0, 768), np.float32)
    kcuts = cuts_from_keyframes(times)
    timings["decode_and_embed_s"] = round(time.time() - t0, 2)
    print(f"[scenes] {len(times)} keyframes scored on {model.device}, {len(kcuts)} encoder-marked cuts "
          f"({timings['decode_and_embed_s']}s)", file=log, flush=True)

    t0 = time.time()
    st = times
    vcuts = visual_cuts(st, emb)
    cuts = np.unique(np.concatenate([kcuts, vcuts])) if len(vcuts) else kcuts
    scores = frame_scores(emb, txt, len(pr["positive"]))
    t1 = time.time()
    print("[scenes] reading subtitles", file=log, flush=True)
    subs = _subtitle_sources(video)
    sub_origins = [x["origin"] for x in subs]
    speech, sound = subtitle_cues(subs)
    timings["subtitles_s"] = round(time.time() - t1, 2)
    speech_src = "subtitles" if speech else None
    if words:
        speech, speech_src = speech_intervals(words=words), "whisper words"
    blocks, stats = find_blocks(st, scores, cuts, duration, speech=speech, sound_cues=sound,
                                nudity=nudity_segments, **{k: v for k, v in p.items() if k in DEFAULTS})
    segs = to_segments(blocks, p["cut_threshold"], p["review_threshold"])
    timings["aggregate_s"] = round(time.time() - t0, 2)
    timings["elapsed_s"] = round(time.time() - t_all, 2)
    if cache is not None:
        cache.update(times=st, scores=scores, emb=emb, cuts=cuts)
    info = {
        "model": f"{MODEL_REPO}@{MODEL_REVISION[:7]}", "device": model.device,
        "prompts": prompts_src, "n_positive_prompts": len(pr["positive"]), "n_neutral_prompts": len(pr["neutral"]),
        "settings": {k: p[k] for k in DEFAULTS},
        "keyframes": int(len(times)), "encoder_cuts": int(len(kcuts)), "visual_cuts": int(len(vcuts)),
        "speech_source": speech_src, "subtitle_tracks": sub_origins, "sound_cues": len(sound),
        "nudity_cue": nudity_segments is not None,
        **stats, "segments": len(segs),
        "timings": timings, "elapsed_s": timings["elapsed_s"],
    }
    return {"segments": segs, "blocks": blocks, "info": info}
