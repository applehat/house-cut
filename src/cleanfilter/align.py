"""Forced alignment of known text to audio with a wav2vec2 CTC model (ONNX), and word-edge refinement.

Used to time the words of a subtitle cue inside a short window of audio: subtitles say *what* is said
(closely, for SDH tracks) and roughly when; the aligner finds where each word actually is.

Model: facebook/wav2vec2-large-960h-lv60-self (Apache-2.0), an ONNX export (fp32, 1.26 GB) downloaded on
first use from a pinned revision to the models folder and checked against its sha256. The smaller
wav2vec2-base-960h aligned clean speech as well but failed more often on shouted lines (measured on
Deadpool & Wolverine). The model outputs 32 characters (A-Z, apostrophe, word separator "|", blank)
every 20 ms. It runs on the CPU (about 0.8 s per 10 s window on an i7 laptop) or with onnxruntime's
CUDA provider when its libraries are installed.

The aligner is a plain CTC Viterbi over the character sequence with "star" tokens at both ends that
can absorb speech not in the text (a neighbouring line the subtitles skipped, shouting, a crowd), at a
small penalty, so the cue's words are not forced onto someone else's speech.
"""
from __future__ import annotations

import hashlib
import os
import re
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SR = 16000
HOP = 320              # samples per output frame (20 ms)
RECEPTIVE = 400        # samples seen by the first frame
VOCAB = ["<pad>", "<s>", "</s>", "<unk>", "|", "E", "T", "A", "O", "N", "I", "H", "S", "R", "D", "L", "U",
         "M", "W", "C", "F", "G", "Y", "P", "B", "V", "K", "'", "X", "J", "Q", "Z"]
BLANK = 0
SEP = 4
_IDX = {c: i for i, c in enumerate(VOCAB)}

MODEL = {
    "name": "wav2vec2-large-960h-lv60-self",
    "url": "https://huggingface.co/linandrea/wav2vec2-large-960h-lv60-self-onnx/resolve/"
           "20eaa6d7ea9cd7abb5460b4a697010ca3562377d/onnx/model.onnx",
    "file": "wav2vec2-large-960h-lv60-self.onnx",
    "sha256": "581a140ecbe710e3cc7727a5faf9355f90d65d70771ed2d20f34a7add65e845c",
    "size": 1262287408,
    "licence": "Apache-2.0 (facebook/wav2vec2-large-960h-lv60-self, ONNX export)",
}


def frame_time(i: float) -> float:
    """Centre time (s, from the window start) of output frame i."""
    return (i * HOP + RECEPTIVE / 2) / SR


# ------------------------------------------------------------------ text
_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen " \
        "sixteen seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def _say(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        return _ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + _say(n % 100))
    if n < 1_000_000:
        return _say(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + _say(n % 1000))
    return " ".join(_ONES[int(c)] for c in str(n))


def spoken_chars(word: str) -> str:
    """The characters the acoustic model can emit for one written word ("" when none): upper-case
    letters and apostrophes; digits spelled out (as separate words, joined with '|')."""
    w = word.replace("\u2019", "'").replace("&", " and ")
    w = re.sub(r"\d+", lambda m: " " + _say(int(m.group())) + " ", w)
    parts = [re.sub(r"[^A-Z']", "", p.upper()).strip("'") for p in w.split()]
    return "|".join(p for p in parts if p)


# ------------------------------------------------------------------ model
_lock = threading.Lock()
_session = None
_session_key = None


def model_path(log=sys.stderr) -> Path:
    env = os.environ.get("CLEANFILTER_ALIGN_MODEL")
    if env:
        return Path(env)
    from .whispercpp import download, models_dir
    dest = models_dir() / MODEL["file"]
    if not dest.exists():
        download(MODEL["url"], dest, log, MODEL["file"])
        want = MODEL.get("sha256")
        if want:
            h = hashlib.sha256()
            with open(dest, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            if h.hexdigest() != want:
                dest.unlink()
                raise RuntimeError(f"checksum mismatch for {dest.name}; download removed")
    return dest


def session(device: str = "auto", log=sys.stderr):
    """A cached onnxruntime session for the aligner model."""
    global _session, _session_key
    import onnxruntime as ort
    ort.set_default_logger_severity(4)  # a missing CUDA provider library is not an error here
    path = model_path(log)
    provs = ["CPUExecutionProvider"]
    if device != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers():
        provs = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    key = (str(path), tuple(provs))
    with _lock:
        if _session is None or _session_key != key:
            so = ort.SessionOptions()
            so.log_severity_level = 3
            try:
                _session = ort.InferenceSession(str(path), so, providers=provs)
            except Exception:
                _session = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
            _session_key = key
        return _session


def emissions(audio: np.ndarray, device: str = "auto", log=sys.stderr) -> np.ndarray:
    """(frames, 32) log-probabilities for a mono 16 kHz float32 signal."""
    x = np.asarray(audio, dtype=np.float32)
    if len(x) < RECEPTIVE:
        x = np.pad(x, (0, RECEPTIVE - len(x)))
    x = (x - x.mean()) / (x.std() + 1e-7)
    sess = session(device, log)
    with _lock:
        logits = sess.run(None, {sess.get_inputs()[0].name: x[None, :]})[0][0]
    logits = logits.astype(np.float64)
    m = logits.max(axis=1, keepdims=True)
    return (logits - m - np.log(np.exp(logits - m).sum(axis=1, keepdims=True))).astype(np.float32)


# ------------------------------------------------------------------ CTC forced alignment
STAR = -1


@dataclass
class AlignedWord:
    index: int            # position in the input word list
    text: str
    start: float          # seconds from the window start
    end: float
    score: float          # mean per-character probability, 0..1


def _viterbi(em: np.ndarray, labels: list[int], star_penalty: float) -> list[tuple[int, int]] | None:
    """Best CTC path. labels may contain STAR (any non-blank sound). Returns, per frame, the index
    into `labels` of the label emitted (or -1 for blank), as (frame, label_pos) pairs for non-blank
    frames; None when the audio is too short for the text."""
    T = em.shape[0]
    star_row = em[:, 1:].max(axis=1) - star_penalty
    ext = [BLANK]
    for lab in labels:
        ext += [lab, BLANK]
    S = len(ext)
    if T < len(labels):
        return None
    emis = np.empty((T, S), dtype=np.float32)
    for s, lab in enumerate(ext):
        emis[:, s] = star_row if lab == STAR else em[:, lab]
    # a label may skip the blank before it when it differs from the label two states back
    skip = np.zeros(S, dtype=bool)
    for s in range(2, S):
        if ext[s] != BLANK and ext[s] != ext[s - 2]:
            skip[s] = True
    NEG = -1e30
    dp = np.full(S, NEG, dtype=np.float64)
    dp[0] = emis[0, 0]
    if S > 1:
        dp[1] = emis[0, 1]
    back = np.zeros((T, S), dtype=np.int8)  # 0 stay, 1 from s-1, 2 from s-2
    for t in range(1, T):
        stay = dp
        prev1 = np.concatenate(([NEG], dp[:-1]))
        prev2 = np.concatenate(([NEG, NEG], dp[:-2]))
        prev2 = np.where(skip, prev2, NEG)
        best = np.maximum(np.maximum(stay, prev1), prev2)
        b = np.where(best == stay, 0, np.where(best == prev1, 1, 2)).astype(np.int8)
        dp = best + emis[t]
        back[t] = b
    s = S - 1 if dp[S - 1] >= dp[S - 2] else S - 2
    path = []
    for t in range(T - 1, -1, -1):
        if ext[s] != BLANK:
            path.append((t, (s - 1) // 2))
        s -= int(back[t, s])
        if s < 0:
            return None
    path.reverse()
    return path


def align(em: np.ndarray, words: list[str], star_penalty: float = 2.0, star_ends: bool = True
          ) -> list[AlignedWord]:
    """Align written words to emissions. Words with no speakable characters are skipped.
    Returns one AlignedWord per aligned word (times from the window start)."""
    labels: list[int] = []
    owner: list[int] = []      # word index for each label (-1 for separators/stars)
    if star_ends:
        labels.append(STAR)
        owner.append(-1)
    first = True
    for wi, w in enumerate(words):
        chars = spoken_chars(w)
        if not chars:
            continue
        if not first:
            labels.append(SEP)
            owner.append(-1)
        first = False
        for c in chars:
            if c == "|":
                labels.append(SEP)
                owner.append(-1)
            else:
                labels.append(_IDX.get(c, 3))
                owner.append(wi)
    if star_ends:
        labels.append(SEP)
        owner.append(-1)
        labels.append(STAR)
        owner.append(-1)
    if all(o < 0 for o in owner):
        return []
    path = _viterbi(em, labels, star_penalty)
    if path is None:
        return []
    probs = np.exp(em)
    spans: dict[int, list[int]] = {}
    char_best: dict[int, float] = {}
    for t, li in path:
        wi = owner[li]
        if wi < 0:
            continue
        spans.setdefault(wi, []).append(t)
        p = float(probs[t, labels[li]])
        char_best[li] = max(char_best.get(li, 0.0), p)
    out = []
    for wi, frames in sorted(spans.items()):
        lis = [li for li, o in enumerate(owner) if o == wi]
        sc = float(np.mean([char_best.get(li, 0.0) for li in lis])) if lis else 0.0
        out.append(AlignedWord(wi, words[wi], frame_time(min(frames)) - HOP / SR / 2,
                               frame_time(max(frames)) + HOP / SR / 2, sc))
    return out


# ------------------------------------------------------------------ energy refinement
def envelope(audio: np.ndarray, step: float = 0.01) -> np.ndarray:
    """RMS in dB per `step` seconds."""
    n = int(SR * step)
    k = len(audio) // n
    if k == 0:
        return np.zeros(0, dtype=np.float32)
    x = audio[: k * n].reshape(k, n).astype(np.float64)
    return (10 * np.log10((x ** 2).mean(axis=1) + 1e-12)).astype(np.float32)


def refine_edges(env: np.ndarray, start: float, end: float, lo: float, hi: float, step: float = 0.01,
                 drop_db: float = 18.0, max_ext: tuple[float, float] = (0.15, 0.30)) -> tuple[float, float]:
    """Widen [start, end] (seconds in the envelope's timeline) to where the sound around the word has
    died away: the envelope falls `drop_db` below the word's peak, or a local minimum. Never beyond
    [lo, hi] (the neighbouring words) nor by more than max_ext (before, after). Never shrinks."""
    if len(env) == 0:
        return start, end
    i0, i1 = max(0, int(start / step)), min(len(env) - 1, int(np.ceil(end / step)))
    if i1 < i0:
        return start, end
    peak = float(env[i0:i1 + 1].max())
    thr = peak - drop_db
    a = i0
    stop_a = max(0, int(max(lo, start - max_ext[0]) / step))
    while a - 1 >= stop_a and env[a - 1] > thr:
        a -= 1
    b = i1
    stop_b = min(len(env) - 1, int(min(hi, end + max_ext[1]) / step))
    while b + 1 <= stop_b and env[b + 1] > thr:
        b += 1
    return min(start, max(a * step, min(lo, start))), max(end, min((b + 1) * step, max(hi, end)))
