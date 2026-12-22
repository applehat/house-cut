"""whisper.cpp transcription backend (CUDA build in the NVIDIA image, CPU builds elsewhere).

Runs ``whisper-cli`` on a 16 kHz mono WAV extracted with ffmpeg and maps its full JSON
output (`-ojf`) into the same `Word` list that the faster-whisper path produces.

Why `-ml 1 -sow` with VAD: when VAD is enabled, whisper.cpp removes silence before
decoding, so the per-token timestamps in the JSON are on the shortened "speech only"
timeline. Segment timestamps, however, are mapped back to the original timeline by
whisper-cli, and with `-ml 1 -sow` every segment is one word. Without VAD the token
timestamps (original timeline) are used instead, because word-segment ends extend to the
start of the next word.
"""
from __future__ import annotations

import functools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

from .wordlist import normalize

HF_MODELS = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main"
HF_VAD = "https://huggingface.co/ggml-org/whisper-vad/resolve/main"
VAD_MODEL = "ggml-silero-v6.2.0.bin"
DEFAULT_MODEL = "large-v3-turbo"

KNOWN_MODELS = [
    "large-v3-turbo", "large-v3-turbo-q8_0", "large-v3-turbo-q5_0",
    "large-v3", "medium", "medium.en", "small", "small.en", "base", "base.en", "tiny", "tiny.en",
]

_DTW_PRESETS = {
    "tiny": "tiny", "tiny.en": "tiny.en", "base": "base", "base.en": "base.en",
    "small": "small", "small.en": "small.en", "medium": "medium", "medium.en": "medium.en",
    "large-v1": "large.v1", "large-v2": "large.v2", "large-v3": "large.v3",
    "large-v3-turbo": "large.v3.turbo",
}

_SPECIAL = re.compile(r"^\[_.*\]$")
_PROGRESS = re.compile(r"progress\s*=\s*(\d+)%")
_SEG_LINE = re.compile(r"^\[(\d+):(\d+):(\d+)[.,](\d+)\s*-->\s*(\d+):(\d+):(\d+)[.,](\d+)\]")


# ------------------------------------------------------------------ locations
def binary() -> str | None:
    """Path to whisper-cli, or None."""
    env = os.environ.get("CLEANFILTER_WHISPERCPP_BIN")
    if env:
        return env if Path(env).exists() else None
    for name in ("whisper-cli", "whisper-cpp"):
        p = shutil.which(name)
        if p:
            return p
    for p in ("/usr/local/bin/whisper-cli", "/opt/whisper.cpp/bin/whisper-cli"):
        if Path(p).exists():
            return p
    # Windows: the folder created by scripts/setup-windows-gpu.ps1 (tools/whispercpp/Release)
    from .wordlist import project_root
    for base in (models_dir().parent / "tools", project_root() / "tools"):
        for sub in ("whispercpp/Release", "whispercpp"):
            p = base / sub / "whisper-cli.exe"
            if p.exists():
                return str(p)
    return None


def models_dir() -> Path:
    env = os.environ.get("CLEANFILTER_MODELS_DIR")
    if env:
        return Path(env)
    cfg = os.environ.get("CLEANFILTER_CONFIG")
    if cfg:
        return Path(cfg) / "models"
    if Path("/config").is_dir():
        return Path("/config/models")
    from .wordlist import project_root
    return project_root() / "models"


def model_filename(model: str) -> str:
    m = model.strip()
    if m.startswith("ggml-"):
        m = m[5:]
    if m.endswith(".bin"):
        m = m[:-4]
    return f"ggml-{m}.bin"


def model_key(model: str) -> str:
    return model_filename(model)[5:-4]


def dtw_preset(model: str) -> str | None:
    k = re.sub(r"-q\d_\w+$", "", model_key(model))
    return _DTW_PRESETS.get(k)


# stderr lines worth echoing into the job log (backend / device initialisation)
_INIT_KEYS = ("cuda", "gpu", "backend", "ggml_", "system_info", "devices")


@functools.lru_cache(maxsize=None)
def binary_info(path: str) -> dict:
    """Inspect whisper-cli: supported flags and whether it was linked with CUDA."""
    info = {"path": path, "vad": False, "dtw": False, "cuda_build": False}
    try:
        h = subprocess.run([path, "--help"], capture_output=True, text=True, timeout=30)
        txt = h.stdout + h.stderr
        info["vad"] = "--vad" in txt
        info["dtw"] = "--dtw" in txt
    except Exception:
        pass
    if sys.platform == "win32":
        # Windows builds ship ggml-cuda.dll (and the CUDA runtime) next to whisper-cli.exe
        info["cuda_build"] = (Path(path).resolve().parent / "ggml-cuda.dll").exists()
        return info
    try:
        ldd = subprocess.run(["ldd", path], capture_output=True, text=True, timeout=30)
        info["cuda_build"] = "libggml-cuda" in ldd.stdout or "libcudart" in ldd.stdout
    except Exception:
        pass
    return info


# ------------------------------------------------------------------ downloads
def download(url: str, dest: Path, log=sys.stderr, label: str | None = None) -> Path:
    """Download url to dest (atomic), logging progress. Returns dest."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    label = label or dest.name
    tmp = dest.with_name(dest.name + f".part{os.getpid()}")
    print(f"[whisper.cpp] downloading {label} from {url}", file=log, flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "cleanfilter"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            done = 0
            next_pct = 0
            next_t = t0 + 10
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                now = time.time()
                if total:
                    pct = int(done * 100 / total)
                    if pct >= next_pct or now >= next_t:
                        rate = done / max(now - t0, 1e-3) / 1e6
                        print(f"[whisper.cpp] download {label}: {pct}% "
                              f"({done / 1e6:.0f}/{total / 1e6:.0f} MB, {rate:.1f} MB/s)", file=log, flush=True)
                        next_pct = pct + 5
                        next_t = now + 10
                elif now >= next_t:
                    print(f"[whisper.cpp] download {label}: {done / 1e6:.0f} MB", file=log, flush=True)
                    next_t = now + 10
        if total and tmp.stat().st_size != total:
            raise IOError(f"incomplete download of {label}: {tmp.stat().st_size} of {total} bytes")
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink()
    print(f"[whisper.cpp] downloaded {label} ({dest.stat().st_size / 1e6:.0f} MB) in {time.time() - t0:.0f}s",
          file=log, flush=True)
    return dest


def ensure_model(model: str, log=sys.stderr) -> Path:
    p = Path(model)
    if model.endswith(".bin") and p.exists():
        return p
    fn = model_filename(model)
    return download(f"{HF_MODELS}/{fn}", models_dir() / fn, log, fn)


def ensure_vad_model(log=sys.stderr) -> Path:
    env = os.environ.get("CLEANFILTER_WHISPERCPP_VAD_MODEL")
    if env:
        return Path(env)
    return download(f"{HF_VAD}/{VAD_MODEL}", models_dir() / VAD_MODEL, log, VAD_MODEL)


# ------------------------------------------------------------------ JSON -> words
def _is_special(tok: str) -> bool:
    return bool(_SPECIAL.match(tok.strip()))


def _split_pieces(text: str) -> list[str]:
    """Split a word on hyphens like the faster-whisper path does."""
    return [p for p in re.split(r"[-\u2013\u2014]", text) if normalize(p)]


def _emit(words: list, start: float, end: float, raw: str, prob: float) -> None:
    raw = raw.strip()
    parts = _split_pieces(raw)
    if len(parts) > 1:
        span = max(0.0, end - start) / len(parts)
        for k, p in enumerate(parts):
            words.append((start + k * span, start + (k + 1) * span, normalize(p), p.strip(), prob))
    elif normalize(raw):
        words.append((start, end, normalize(raw), raw, prob))


def _group_tokens_into_words(tokens: list[dict]) -> list[dict]:
    """Group whisper.cpp BPE tokens into words: a token starting with a space begins a new
    word; punctuation and sub-word tokens attach to the current word."""
    groups: list[dict] = []
    for t in tokens:
        txt = t.get("text", "")
        if _is_special(txt) or txt == "":
            continue
        if txt.startswith(" ") or not groups:
            groups.append({"text": txt, "tokens": [t]})
        else:
            groups[-1]["text"] += txt
            groups[-1]["tokens"].append(t)
    return groups


def _tok_times(t: dict) -> tuple[float, float] | None:
    off = t.get("offsets")
    if not off:
        return None
    return off["from"] / 1000.0, off["to"] / 1000.0


def max_word_duration(text: str) -> float:
    """Upper bound (seconds) for how long one spoken word lasts: 0.35 s plus 0.1 s per letter."""
    return 0.35 + 0.1 * len(normalize(text))


def words_from_json(doc: dict, vad: bool) -> tuple[list[tuple], list[dict], str]:
    """Map whisper-cli -ojf JSON to (words, transcript, timing_method).

    words: list of (start, end, normalized, raw, prob) tuples, seconds on the original timeline.
    vad=True means whisper-cli ran with --vad -ml 1 -sow (one word per segment).
    """
    segs = doc.get("transcription") or []
    words: list[tuple] = []
    transcript: list[dict] = []

    if vad:
        method = "word-segments (-ml 1 -sow, VAD-mapped segment times)"
        for s in segs:
            text = s.get("text", "")
            toks = [t for t in s.get("tokens") or [] if not _is_special(t.get("text", ""))]
            if not normalize(text):
                continue
            a = s["offsets"]["from"] / 1000.0
            b = s["offsets"]["to"] / 1000.0
            # The segment end is not the end of the word: whisper.cpp stretches it over the silence,
            # music or sound effects up to the next speech (a "word" can last minutes), and a mute
            # follows the word's end. Cap it at a plausible spoken length.
            b = min(b, a + max_word_duration(text))
            probs = [float(t.get("p", 1.0)) for t in toks] or [1.0]
            _emit(words, a, max(b, a), text, min(probs))
            transcript.append({"start": round(a, 3), "end": round(b, 3), "text": text.strip()})
        return words, transcript, method

    method = "token timestamps"
    for s in segs:
        a = s["offsets"]["from"] / 1000.0
        b = s["offsets"]["to"] / 1000.0
        transcript.append({"start": round(a, 3), "end": round(b, 3), "text": s.get("text", "").strip()})
        prev_end = a
        for g in _group_tokens_into_words(s.get("tokens") or []):
            times = [x for x in (_tok_times(t) for t in g["tokens"]) if x]
            if times:
                ws = times[0][0]
                we = max(x[1] for x in times)
            else:
                ws = we = prev_end
            if we <= ws:
                we = ws + 0.01
            prev_end = we
            probs = [float(t.get("p", 1.0)) for t in g["tokens"]] or [1.0]
            _emit(words, ws, we, g["text"], min(probs))
    return words, transcript, method


# ------------------------------------------------------------------ progress
def fmt_clock(s: float) -> str:
    s = max(0, int(s))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


class ProgressReporter:
    """Prints '[whisper-progress] <backend> <model> <pos> / <dur> (<pos>s/<dur>s)' lines (throttled)."""

    def __init__(self, backend: str, model: str, duration: float, log=sys.stderr, min_interval: float = 2.0):
        self.backend, self.model, self.duration, self.log = backend, model, max(duration, 0.001), log
        self.min_interval = min_interval
        self.last_t = 0.0
        self.last_pos = -1.0
        self.lock = threading.Lock()

    def update(self, pos: float, force: bool = False) -> None:
        pos = max(0.0, min(pos, self.duration))
        with self.lock:
            now = time.time()
            if not force and (now - self.last_t < self.min_interval or pos <= self.last_pos):
                return
            self.last_t, self.last_pos = now, pos
            print(f"[whisper-progress] {self.backend} {self.model} {fmt_clock(pos)} / {fmt_clock(self.duration)}"
                  f" ({pos:.1f}/{self.duration:.1f}s)", file=self.log, flush=True)


def detect_language(wav: Path, model: str = DEFAULT_MODEL, device: str = "auto", log=sys.stderr) -> tuple[str | None, float]:
    """Whisper's language detection on a short WAV (`whisper-cli -dl`): (two-letter code, probability)."""
    from . import devices
    exe = binary()
    if not exe:
        raise RuntimeError("whisper-cli not found (set CLEANFILTER_WHISPERCPP_BIN)")
    binfo = binary_info(exe)
    model_path = ensure_model(model, log)
    want_gpu = binfo["cuda_build"] and (device or "auto").lower() != "cpu" and devices.cuda_available()
    cmd = [exe, "-m", str(model_path), "-f", str(wav), "-dl", "-l", "auto"] + ([] if want_gpu else ["-ng"])
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=600)
    m = re.search(r"auto-detected language:\s*([a-z]{2,3})\s*\(p\s*=\s*([0-9.]+)\)", (r.stdout or "") + (r.stderr or ""))
    if not m:
        return None, 0.0
    return m.group(1), float(m.group(2))


# ------------------------------------------------------------------ run
def transcribe(video: Path, model: str = DEFAULT_MODEL, language: str | None = "en",
               threads: int = 0, audio_stream: int | None = None, vad: bool | None = None,
               device: str = "auto", dtw: bool = False, beam_size: int = 5,
               duration: float | None = None, log=sys.stderr,
               channel: int | None = None, wav: Path | None = None) -> tuple[list, dict]:
    """wav: an already decoded 16 kHz mono WAV of the audio to transcribe (skips extraction)."""
    from . import devices, media
    from .profanity import Word, extract_audio

    exe = binary()
    if not exe:
        raise RuntimeError("whisper-cli not found (set CLEANFILTER_WHISPERCPP_BIN)")
    binfo = binary_info(exe)
    t0 = time.time()
    model_path = ensure_model(model, log)
    use_vad = binfo["vad"] if vad is None else (vad and binfo["vad"])
    if vad and not binfo["vad"]:
        print("warning: this whisper-cli has no --vad support; running without VAD", file=log)
    vad_path = None
    if use_vad:
        try:
            vad_path = ensure_vad_model(log)
        except Exception as e:
            print(f"warning: could not get VAD model ({e}); running without VAD", file=log)
            use_vad = False
    t_load = time.time() - t0

    dev_pref = (device or "auto").lower()
    want_gpu = binfo["cuda_build"] and dev_pref != "cpu" and devices.cuda_available()
    dur = duration or media.duration(video) or 0.0
    key = model_key(model) if not model.endswith(".bin") else Path(model).stem.replace("ggml-", "")

    with tempfile.TemporaryDirectory() as td:
        if wav is None:
            wav = Path(td) / "a.wav"
            extract_audio(video, wav, audio_stream, log, channel)
        out = Path(td) / "wcpp"
        cmd = [exe, "-m", str(model_path), "-f", str(wav), "-ojf", "-of", str(out), "-pp",
               "-l", language or "auto", "-bs", str(beam_size)]
        if threads and threads > 0:
            cmd += ["-t", str(threads)]
        if not want_gpu:
            cmd.append("-ng")
        if use_vad:
            cmd += ["--vad", "-vm", str(vad_path), "-ml", "1", "-sow"]
        preset = dtw_preset(key) if dtw else None
        if preset and binfo["dtw"] and not use_vad:
            cmd += ["-dtw", preset, "-nfa"]  # DTW needs flash attention off
        print(f"[whisper.cpp] {key} on {'GPU' if want_gpu else 'CPU'}, vad={'on' if use_vad else 'off'}",
              file=log, flush=True)
        reporter = ProgressReporter("whisper.cpp", key, dur, log)
        reporter.update(0.0, force=True)
        t1 = time.time()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                errors="replace", bufsize=1)
        err_lines: list[str] = []
        gpu_seen = {"cuda": False, "none": False}
        init_logged = [0]

        def read_err():
            for line in proc.stderr:
                err_lines.append(line.rstrip())
                low = line.lower()
                # surface how whisper.cpp initialised its backend, so a silent CPU fallback is visible
                if init_logged[0] < 25 and any(k in low for k in _INIT_KEYS):
                    init_logged[0] += 1
                    print(f"[whisper.cpp] {line.rstrip()[:300]}", file=log, flush=True)
                if "no gpu found" in low or "found 0 cuda devices" in low:
                    gpu_seen["none"] = True
                elif "using cuda" in low or "cuda0 total size" in low:
                    gpu_seen["cuda"] = True
                m = _PROGRESS.search(line)
                if m and not use_vad:
                    reporter.update(dur * int(m.group(1)) / 100.0)
            if len(err_lines) > 400:
                del err_lines[:-400]

        th = threading.Thread(target=read_err, daemon=True)
        th.start()
        for line in proc.stdout:
            m = _SEG_LINE.match(line.strip())
            if m:
                h, mi, s, ms = (int(x) for x in m.groups()[4:])
                reporter.update(h * 3600 + mi * 60 + s + ms / 1000.0)
        rc = proc.wait()
        th.join(timeout=10)
        t_tx = time.time() - t1
        if rc != 0:
            tail = "\n".join(err_lines[-15:])
            raise RuntimeError(f"whisper-cli failed (exit {rc}):\n{tail}")
        reporter.update(dur, force=True)
        doc = json.loads(Path(str(out) + ".json").read_text(encoding="utf-8"))

    tuples, transcript, method = words_from_json(doc, vad=use_vad)
    words = [Word(a, b, n, raw, p) for a, b, n, raw, p in tuples]
    # "no GPU found" alone is not a fallback: the VAD model always initialises on the CPU and prints
    # it even when the transcription model is running on CUDA. Trust an explicit CUDA init instead.
    dev = "cuda" if (want_gpu and (gpu_seen["cuda"] or not gpu_seen["none"])) else "cpu"
    if want_gpu and dev == "cpu":
        print("warning: whisper.cpp was asked to use the GPU but reported none; it ran on the CPU", file=log, flush=True)
    ftype = (doc.get("model") or {}).get("ftype")
    meta = {"backend": "whisper.cpp", "model": key, "device": dev,
            "compute_type": f"ggml ftype {ftype}" if ftype is not None else "ggml",
            "language": (doc.get("result") or {}).get("language") or language,
            "vad": bool(use_vad), "dtw": "-dtw" in cmd, "word_timing": method,
            "model_load_s": round(t_load, 2), "transcribe_s": round(t_tx, 2),
            "transcript": transcript}
    return words, meta

