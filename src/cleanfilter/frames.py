"""Correct video frames at a given time, for thumbnails and every detector that seeks.

Why this exists: ``ffmpeg -ss T -i file -frames:v 1`` is not reliable. In an MPEG transport stream
(.m2ts/.ts, no index) ffmpeg's seek lands on whatever packet is near T, often a P/B frame whose
reference pictures were never decoded. The HEVC decoder then conceals the missing references and
outputs a grey, blocky picture ("Could not find ref with POC ..."). Every frame until the next
keyframe is garbage. A detector fed those frames scores noise; a reviewer sees a grey thumbnail.

The fix is the same everywhere: seek to a point *before* T (far enough back that a keyframe lies
between the landing point and T), decode forward, and drop every frame before T inside the filter
graph (before scaling or tone-mapping, so discarded frames cost only decoding). Containers with a
seek index (Matroska, MP4/MOV) already land on the keyframe at or before T, so they need no
pre-roll. As a last guard, a frame that looks like decoder concealment (mostly one flat grey) is
fetched again from further back.

Times are on the film's own timeline: ffmpeg's input -ss already accounts for a container start
time (a Blu-ray .m2ts starts at 600 s), and without -copyts frame timestamps restart at the seek
point, so frame k of a window starting at T is at T + k / fps.

HDR (PQ / HLG) sources are tone-mapped to SDR BT.709 at the small output size, so thumbnails and
detector inputs are not washed out.
"""
from __future__ import annotations

import functools
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

try:  # numpy/OpenCV come with the analysis extras; thumbnails fall back to plain ffmpeg without them
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

# zscale/tonemap chain (needs ffmpeg built with libzimg, as the gyan.dev and Debian builds are).
TONEMAP = ("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=tonemap=hable:desat=0,"
           "zscale=t=bt709:m=bt709:r=tv")

# Containers whose seeks are imprecise (no index): seek this many seconds before the target.
# Blu-ray / broadcast GOPs are at most ~1-2 s; 3 s also absorbs the demuxer's seek imprecision.
UNINDEXED_FORMATS = ("mpegts", "mpeg", "mpegvideo", "hevc", "h264", "vob", "dvd", "m2ts")
PREROLL_UNINDEXED = 3.0
# Retry for a frame that still looks corrupt (overcast grey skies trigger this ~1% of the time; a
# retry only costs time, the result is the same correct frame).
RETRY_PREROLLS = (8.0,)


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    codec: str | None
    transfer: str | None
    format_name: str
    start_time: float
    duration: float
    pix_fmt: str | None = None

    @property
    def hdr(self) -> bool:
        return self.transfer in ("smpte2084", "arib-std-b67")

    @property
    def indexed(self) -> bool:
        names = set(self.format_name.split(","))
        return not (names & set(UNINDEXED_FORMATS))

    @property
    def preroll(self) -> float:
        return 0.0 if self.indexed else PREROLL_UNINDEXED

    def out_height(self, width: int) -> int:
        w = min(width, self.width)
        return int(round(self.height * w / self.width / 2) * 2)


@functools.lru_cache(maxsize=64)
def _probe_cached(path: str, mtime: float) -> VideoInfo:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,codec_name,color_transfer,pix_fmt:format=format_name,start_time,duration",
         "-of", "json", path], check=True, capture_output=True, text=True).stdout
    j = json.loads(out)
    # an .m2ts lists the stream twice (once inside its program): take the first with a size
    st = next((s for s in j.get("streams") or [] if s.get("width")), {})
    fmt = j.get("format") or {}

    def num(v, d=0.0):
        try:
            return float(v)
        except (TypeError, ValueError):
            return d
    return VideoInfo(width=int(st.get("width") or 0), height=int(st.get("height") or 0),
                     codec=st.get("codec_name"), transfer=st.get("color_transfer"),
                     format_name=str(fmt.get("format_name") or ""), start_time=num(fmt.get("start_time")),
                     duration=num(fmt.get("duration")), pix_fmt=st.get("pix_fmt"))


def probe(video: str | Path) -> VideoInfo:
    p = str(video)
    try:
        m = os.path.getmtime(p)
    except OSError:
        m = 0.0
    return _probe_cached(p, m)


def output_filter(info: VideoInfo, width: int | None, tonemap: bool = True, crop: str | None = None) -> list[str]:
    """Scale first (cheap at the source size, and tone-mapping is then done on few pixels), then
    tone-map HDR. `crop` is an ffmpeg crop expression applied before scaling."""
    vf = []
    if crop:
        vf.append(f"crop={crop}")
    if width:
        vf.append(f"scale='min({width},iw)':-2:flags=bilinear")
    if tonemap and info.hdr:
        vf.append(TONEMAP)
    return vf


@functools.lru_cache(maxsize=1)
def has_filter(name: str) -> bool:
    try:
        out = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True).stdout
    except OSError:
        return False
    return any(len(parts) > 1 and parts[1] == name for parts in (line.split() for line in out.splitlines()))


# Hardware decode modes, fastest first:
#   "cuda-scale": NVDEC decode, frames stay on the GPU, fps/trim and scale_cuda there, only the small
#                 picture is copied back (4K HEVC at 2 fps: ~15x real time vs ~1.4x for "cuda").
#   "cuda":       NVDEC decode, every full-size frame copied back to the CPU (older ffmpeg builds
#                 without scale_cuda).
#   "cpu":        software decode.
HW_MODES = ("cuda-scale", "cuda", "cpu")


def hw_chain(use_cuda: bool) -> list[str]:
    """Decode modes to try in order (each falls back to the next if ffmpeg produces nothing)."""
    if not use_cuda:
        return ["cpu"]
    return (["cuda-scale"] if has_filter("scale_cuda") else []) + ["cuda", "cpu"]


def _hw_modes(video: Path, hwdecode: str | None) -> list[str]:
    if hwdecode in (None, "cpu", "off", "none", "0"):
        return ["cpu"]
    if hwdecode == "auto":
        from .nudity import choose_hwdecode
        use, _ = choose_hwdecode(video)
        return hw_chain(use)
    return hw_chain(True)


def _window_cmd(video: Path, info: VideoInfo, start: float, duration: float | None, fps: float | None,
                width: int | None, tonemap: bool, preroll: float, hw: str = "cpu", frames: int | None = None,
                pix_fmt: str = "bgr24", crop: str | None = None, out: list[str] | None = None,
                skip_nonref: bool = False) -> list[str]:
    """ffmpeg command for frames from `start` (film timeline): seek `preroll` seconds earlier, drop
    frames before `start` in the filter graph (fps start_time / trim), then scale and tone-map.
    skip_nonref: do not decode non-reference frames (about half of an HEVC stream); for sparse
    sampling only, the fps filter then takes the nearest decoded frame (within ~2 frames)."""
    seek = max(0.0, start - preroll)
    skip = start - seek
    vf = []
    if fps:
        # the fps filter drops frames before start_time and emits frames on the grid skip + k/fps
        vf.append(f"fps={fps}:start_time={skip:.4f}")
    elif skip > 1e-4:
        vf.append(f"trim=start={skip:.4f}")
    if skip > 1e-4:
        vf.append("setpts=PTS-STARTPTS")  # output times restart at 0, so -t is the window length
    if hw == "cuda-scale":
        hw_args = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
        if width:
            vf.append(f"scale_cuda='min({width},iw)':-2")
        ten_bit = "10" in (info.pix_fmt or "") or "12" in (info.pix_fmt or "")
        vf += ["hwdownload", "format=p010le" if ten_bit else "format=nv12"]
        vf += output_filter(info, None, tonemap, crop)
    else:
        hw_args = ["-hwaccel", "cuda"] if hw == "cuda" else []
        vf += output_filter(info, width, tonemap, crop)
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-v", "error", *hw_args]
    if skip_nonref:
        cmd += ["-skip_frame", "noref"]
    if seek > 0:
        cmd += ["-ss", f"{seek:.3f}"]
    cmd += ["-i", str(video), "-map", "0:v:0", "-an", "-sn", "-dn"]
    if duration is not None:
        cmd += ["-t", f"{duration:.3f}"]
    if frames:
        cmd += ["-frames:v", str(frames)]
    if vf:
        cmd += ["-vf", ",".join(vf)]
    # passthrough: a raw output is otherwise constant-frame-rate and ffmpeg pads it with duplicated
    # frames (to the source rate, and from 0 up to the first timestamp)
    cmd += ["-fps_mode", "passthrough"]
    cmd += out if out is not None else ["-f", "rawvideo", "-pix_fmt", pix_fmt, "-"]
    return cmd


def looks_corrupt(img: np.ndarray, flat_share: float = 0.2, min_level: float = 50.0) -> bool:
    """True if a frame looks like decoder concealment: a large part of the non-black picture is one
    flat, colourless, mid-bright grey (missing references come out as uniform grey blocks).

    Measured on 8x8 blocks: a block counts when its brightness varies little (std < 3), it has
    almost no colour (|R-G| + |B-G| < 8), it is brighter than `min_level` (dark scenes have large
    flat, near-neutral areas too) and its brightness is within 6 levels of the median of such
    blocks. Near-black blocks (letterbox bars) are ignored. On Deadpool & Wolverine (.m2ts) this
    caught 14 of 14 concealed tone-mapped frames (13 of 14 untone-mapped) and flagged 1 of 634
    correctly decoded frames from both test films, and 4 of 300 random Deadpool & Wolverine frames (all
    overcast grey skies); a flagged good frame only costs a retry. Pre-roll,
    not this test, is the real fix; this is the safety net.
    """
    if img is None or img.size == 0:
        return True
    g = img.astype(np.float32)
    if g.ndim == 2:
        g = g[..., None].repeat(3, axis=2)
    h, w = g.shape[:2]
    bh, bw = h // 8, w // 8
    if bh == 0 or bw == 0:
        return False

    def blocks(a):
        return a[:bh * 8, :bw * 8].reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3).reshape(bh * bw, 64)
    y = blocks(g.mean(axis=2))
    mean, std = y.mean(axis=1), y.std(axis=1)
    chroma = np.abs(blocks(g[..., 2] - g[..., 1])).mean(axis=1) + np.abs(blocks(g[..., 0] - g[..., 1])).mean(axis=1)
    lit = mean > 24
    if lit.sum() < 0.1 * len(mean):
        return False  # black / almost black frame: nothing to judge
    flat = lit & (std < 3.0) & (chroma < 8.0) & (mean > min_level)
    if not flat.any():
        return False
    med = float(np.median(mean[flat]))
    same = flat & (np.abs(mean - med) <= 6)
    return bool(same.sum() >= flat_share * lit.sum())


def _run_raw(cmd: list[str], w: int, h: int) -> tuple[list[np.ndarray], int, str]:
    p = subprocess.run(cmd, capture_output=True)
    n = w * h * 3
    frames = [np.frombuffer(p.stdout[i:i + n], np.uint8).reshape(h, w, 3).copy()  # writable
              for i in range(0, len(p.stdout) - n + 1, n)]
    return frames, p.returncode, p.stderr.decode("utf-8", "replace")[-500:]


def _run_modes(build, modes: list[str], w: int, h: int):
    """Run build(mode) for each decode mode until one yields frames. Returns (frames, rc, stderr,
    remaining modes starting with the one that worked) so later calls skip modes that failed."""
    modes = list(modes) or ["cpu"]
    while True:
        frames, rc, err = _run_raw(build(modes[0]), w, h)
        if frames or len(modes) == 1:
            return frames, rc, err, modes
        modes = modes[1:]


def frame_at(video: str | Path, t: float, width: int | None = 640, tonemap: bool = True,
             hwdecode: str | None = "cpu", guard: bool = True, stats: dict | None = None) -> np.ndarray | None:
    """One correct BGR frame at time t (the first frame shown at or after t), or None past the end.

    Seeks before t by the container's pre-roll, discards frames up to t inside the filter graph,
    and, if the result looks corrupt, retries from further back (RETRY_PREROLLS); the last attempt
    is returned even if it still looks flat (a genuinely flat frame, e.g. a grey title card).
    hwdecode: "cpu" (default: a single frame is decoded fastest without GPU set-up), "auto" or "cuda".
    """
    video = Path(video)
    info = probe(video)
    w = min(width or info.width, info.width)
    h = info.out_height(w)
    modes = _hw_modes(video, hwdecode)
    stats = stats if stats is not None else {}
    prerolls = [info.preroll] + ([p for p in RETRY_PREROLLS if p > info.preroll] if guard else [])
    img = None
    for k, pre in enumerate(prerolls):
        frames, rc, err, modes = _run_modes(lambda m: _window_cmd(video, info, t, None, None, w, tonemap, pre, m, 1),
                                            modes, w, h)
        stats.update(attempts=k + 1, preroll=pre, stderr=err, decoder=modes[0])
        if not frames:
            return img
        img = frames[0]
        if not guard or not looks_corrupt(img):
            stats["corrupt"] = False
            return img
        stats["corrupt"] = True
    return img


def frames_at(video: str | Path, times: list[float], width: int | None = 640, tonemap: bool = True,
              hwdecode: str | None = "cpu", guard: bool = True, workers: int = 4) -> list[np.ndarray | None]:
    """frame_at for several times, a few ffmpeg processes in parallel (order kept)."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max(1, min(workers, len(times) or 1))) as ex:
        return list(ex.map(lambda t: frame_at(video, t, width, tonemap, hwdecode, guard), times))


def iter_window(video: str | Path, start: float, duration: float | None, fps: float, width: int | None = 640,
                tonemap: bool = True, hw: str | list[str] = "cpu", guard: bool = True, stats: dict | None = None):
    """Yield (t, bgr) for frames on the grid start + k/fps within [start, start + duration).

    The window is decoded from the container's pre-roll point; if its first frame looks corrupt,
    the whole window is decoded again from further back (once per RETRY_PREROLLS entry)."""
    video = Path(video)
    info = probe(video)
    w = min(width or info.width, info.width)
    h = info.out_height(w)
    stats = stats if stats is not None else {}
    prerolls = [info.preroll] + ([p for p in RETRY_PREROLLS if p > info.preroll] if guard and start > 0 else [])
    modes = [hw] if isinstance(hw, str) else list(hw or ["cpu"])
    if modes[-1] != "cpu":
        modes.append("cpu")
    frames: list[np.ndarray] = []
    for k, pre in enumerate(prerolls):
        frames, rc, err, modes = _run_modes(
            lambda m: _window_cmd(video, info, start, duration, fps, w, tonemap, pre, m, None), modes, w, h)
        stats.update(attempts=k + 1, preroll=pre, rc=rc, stderr=err, frames=len(frames), decoder=modes[0])
        if not frames or not guard or not looks_corrupt(frames[0]):
            break
    for i, img in enumerate(frames):
        yield start + i / fps, img


def write_jpeg(video: str | Path, t: float, dest: str | Path, width: int = 320, quality: int = 4,
               tonemap: bool = True, hwdecode: str | None = "cpu") -> bool:
    """A correct, tone-mapped JPEG of the frame at t (the last frame if t is past the end).
    Returns False if nothing could be decoded. Without numpy/OpenCV the JPEG is written by ffmpeg
    directly (same seek and tone-mapping, no corrupt-frame guard)."""
    try:
        import cv2
    except ImportError:
        cv2 = None
    if cv2 is None or np is None:
        return _write_jpeg_ffmpeg(video, t, dest, width, quality, tonemap)
    img = frame_at(video, t, width, tonemap, hwdecode)
    if img is None and t > 0:
        info = probe(video)
        # past the end: the last decodable frame (step back until something decodes)
        for back in (0.5, 2.0, 8.0):
            img = frame_at(video, max(0.0, (info.duration or t) - back), width, tonemap, hwdecode)
            if img is not None:
                break
    if img is None:
        return False
    # ffmpeg's -q:v 2..31 scale -> OpenCV 0..100 quality (roughly)
    q = int(max(30, min(98, 100 - (quality - 2) * 4)))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    if not ok:
        return False
    Path(dest).write_bytes(buf.tobytes())
    return True


def _write_jpeg_ffmpeg(video, t, dest, width, quality, tonemap) -> bool:
    video, dest = Path(video), Path(dest)
    info = probe(video)
    out = ["-q:v", str(quality), "-update", "1", "-f", "image2", "-y", str(dest)]
    for start in (t, max(0.0, (info.duration or t) - 0.5), max(0.0, (info.duration or t) - 2.0)):
        cmd = _window_cmd(video, info, start, None, None, width, tonemap, info.preroll, "cpu", 1, out=out)
        subprocess.run(cmd, capture_output=True)
        if dest.exists() and dest.stat().st_size > 0:
            return True
    return False


def clip_args(video: str | Path, start: float, width: int) -> tuple[list[str], list[str], str]:
    """For an ffmpeg command that encodes a clip from `start`: (args before -i, args after -i, -vf
    chain). Seeks a pre-roll earlier on containers without an index and trims to `start` (output
    -ss, which also trims the audio), and tone-maps HDR, so a clip neither opens on grey garbage
    nor looks washed out. Falls back to a plain seek if probing fails."""
    try:
        info = probe(video)
    except Exception:
        return ["-ss", f"{start:.3f}"], [], f"scale='min({width},iw)':-2"
    seek = max(0.0, start - info.preroll)
    before = ["-ss", f"{seek:.3f}"] if seek > 0 else []
    after = ["-ss", f"{start - seek:.3f}"] if start - seek > 1e-3 else []
    return before, after, ",".join(output_filter(info, width, True))
