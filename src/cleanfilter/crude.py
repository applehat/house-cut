"""Crude-sentence filter: flag lines that are sexual or crude by meaning, even with no listed word.

Owner preference (ROADMAP): "butt" alone is fine, but a crude sexual sentence mutes the whole
sentence and blanks its subtitle.

Pipeline:

1. Lines: transcript sentences (Whisper word timings split at . ? ! or pauses) and the cues of
   the fullest English text subtitle track (speaker labels and [sound tags] stripped).
2. Each line is scored with Detoxify's ``unbiased-toxic-roberta`` (ONNX export, quantized,
   ~125 MB, Apache-2.0), head ``sexual_explicit``. The line is scored after listed swear words
   are softened with the clean substitution map ("ass" -> "butt", "dick" -> "jerk"), so a
   plain swear word does not make a line "sexual"; words without a clean entry stay as they are.
3. Lines at or above ``MUTE_THRESHOLD`` become "crude sentence" segments with action mute
   (whole line span; the subtitle becomes ``[...]``). Lines between ``REVIEW_THRESHOLD`` and
   ``MUTE_THRESHOLD`` are added as review-only ``keep`` segments with ``confirmed: false``.
   A transcript sentence and a subtitle cue that overlap are one segment (transcript timing).

Model comparison on Deadpool (2016) is in ROADMAP.md. Weights download on first use into the
models dir (``/config/models/unbiased-toxic-roberta``) with sha256 checks.
"""
from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

import numpy as np

CATEGORY = "crude sentence"
MODEL_NAME = "unbiased-toxic-roberta"
MODEL_REPO = "onnx-community/unbiased-toxic-roberta-ONNX"  # ONNX export of unitary/unbiased-toxic-roberta (Apache-2.0)
MODEL_REVISION = "d1d71b6aa711966a0dba4027b4fcd41c878c8cd5"
MODEL_FILES = {  # local name -> (path in the repo, sha256)
    "model_quantized.onnx": ("onnx/model_quantized.onnx",
                             "b0b5d930d3794c9fc78ffc461e272e12480e060c349ddb5bd2e2faf5d9743ca5"),
    "tokenizer.json": ("tokenizer.json", "2bb1a22cfbe25b8e5a232b7fc4d7fc5073923b45724a5f813b00811bb6620f66"),
    "config.json": ("config.json", "dc2546be1327c9f48a022f2668859263658e5fda0b39f2a163ed05c745d0eeaf"),
}
LABEL = "sexual_explicit"
MUTE_THRESHOLD = 0.5
REVIEW_THRESHOLD = 0.25
MAX_TOKENS = 128
DOWNLOAD_ENV = "CLEANFILTER_CRUDE_DOWNLOAD"  # 0/false/no/off: never download (offline setups)


# ------------------------------------------------------------------ model
def models_dir() -> Path:
    from .whispercpp import models_dir as _md
    return _md()


def model_dir() -> Path:
    return models_dir() / MODEL_NAME


def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_model(log=sys.stderr) -> Path:
    """Download the model files on first use (temp file, sha256 check, atomic rename)."""
    import urllib.request
    d = model_dir()
    missing = [n for n in MODEL_FILES if not (d / n).is_file()]
    if not missing:
        return d
    if os.environ.get(DOWNLOAD_ENV, "1").strip().lower() in ("0", "false", "no", "off"):
        raise RuntimeError(f"crude-sentence model missing in {d} and downloads are disabled ({DOWNLOAD_ENV}=0)")
    d.mkdir(parents=True, exist_ok=True)
    for name in missing:
        remote, sha = MODEL_FILES[name]
        url = f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{remote}"
        dst = d / name
        tmp = dst.with_name(dst.name + f".part{os.getpid()}")
        print(f"[crude] downloading model {name} from {url}", file=log, flush=True)
        t0, next_t = time.time(), time.time() + 5
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "cleanfilter"})
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                total = int(r.headers.get("Content-Length") or 0)
                done = 0
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if total and time.time() >= next_t:
                        next_t = time.time() + 5
                        print(f"[crude] downloading model {name}: {100 * done // total}% "
                              f"({done >> 20}/{total >> 20} MB)", file=log, flush=True)
            got = _sha256(tmp)
            if got != sha:
                raise IOError(f"sha256 mismatch for {name}: got {got}, expected {sha}")
            os.replace(tmp, dst)
        finally:
            if tmp.exists():
                tmp.unlink()
        print(f"[crude] downloaded {name} ({dst.stat().st_size >> 20} MB) in {time.time() - t0:.0f}s",
              file=log, flush=True)
    return d


class Scorer:
    """sexual_explicit probability for a batch of lines (onnxruntime + tokenizers, no torch)."""

    def __init__(self, directory: str | Path | None = None, device: str = "auto", threads: int = 0):
        import json
        import onnxruntime as ort
        from tokenizers import Tokenizer
        d = Path(directory) if directory else ensure_model()
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        self.index = int({v: k for k, v in cfg["id2label"].items()}[LABEL])
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.tok.enable_truncation(max_length=MAX_TOKENS)
        self.tok.enable_padding()
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        prov = ["CPUExecutionProvider"]
        if device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
            prov = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.sess = ort.InferenceSession(str(d / "model_quantized.onnx"), so, providers=prov)
        self.inputs = {i.name for i in self.sess.get_inputs()}
        self.device = "cuda" if "CUDAExecutionProvider" in self.sess.get_providers() else "cpu"

    def score(self, texts: list[str], batch: int = 32) -> np.ndarray:
        out = []
        for k in range(0, len(texts), batch):
            enc = self.tok.encode_batch([t or " " for t in texts[k:k + batch]])
            feed = {"input_ids": np.array([e.ids for e in enc], np.int64)}
            if "attention_mask" in self.inputs:
                feed["attention_mask"] = np.array([e.attention_mask for e in enc], np.int64)
            out.append(self.sess.run(None, feed)[0][:, self.index])
        if not out:
            return np.zeros(0)
        return 1.0 / (1.0 + np.exp(-np.concatenate(out)))


# ------------------------------------------------------------------ pure logic (unit tested)
_SPEAKER = re.compile(r"^\s*(?:-\s*)?[A-Z][\w .'\-]{0,24}:\s+")
_SOUND = re.compile(r"[\(\[][^\)\]]*[\)\]]")
_TAGS = re.compile(r"<[^>]+>|\{[^}]*\}")
_END = re.compile(r"[.!?]+[\"')\]]*$")


def clean_line(text: str) -> str:
    """Subtitle cue -> plain line: no tags, [sound] tags, speaker labels or line breaks."""
    text = _TAGS.sub("", text)
    parts = []
    for ln in text.split("\n"):
        ln = _SOUND.sub("", ln)
        ln = _SPEAKER.sub("", ln)
        ln = ln.strip(" -\u266a#")
        if ln:
            parts.append(ln)
    return " ".join(" ".join(parts).split())


def soften(text: str, wl, subs) -> str:
    """Replace listed words that have a clean substitution ("ass" -> "butt", also inside
    "ass-kicking"); words without a clean entry ("cock") stay, so their meaning is still scored."""
    from .subclean import match_case
    from .wordlist import normalize
    if wl is None or subs is None:
        return text

    def part(m):
        w = m.group()
        n = normalize(w)
        if not n or not wl.match_at([n], 0):
            return w
        rep = subs.word(n)
        return match_case(w, rep) if rep else w

    return re.sub(r"[A-Za-z']+", part, text)


def sentences_from_words(words: list[dict], max_gap: float = 1.0, max_len: float = 12.0) -> list[dict]:
    """Group Whisper words ({start, end, word}) into sentences at . ? ! or pauses."""
    out, cur = [], []

    def flush():
        if cur:
            out.append({"start": float(cur[0]["start"]), "end": float(cur[-1]["end"]),
                        "text": " ".join(str(w["word"]).strip() for w in cur).strip(), "source": "transcript"})
            cur.clear()

    for w in words:
        if cur and (float(w["start"]) - float(cur[-1]["end"]) > max_gap
                    or float(w["end"]) - float(cur[0]["start"]) > max_len):
            flush()
        cur.append(w)
        if _END.search(str(w["word"]).strip()):
            flush()
    flush()
    return [s for s in out if s["text"]]


def lines_from_cues(cues: list[dict]) -> list[dict]:
    out = []
    for c in cues:
        t = clean_line(c["text"])
        if re.search(r"\w", t):
            out.append({"start": float(c["start"]), "end": float(c["end"]), "text": t, "source": "subtitles"})
    return out


def build_segments(lines: list[dict], scores, raw_scores=None, duration: float | None = None,
                   mute_threshold: float = MUTE_THRESHOLD, review_threshold: float = REVIEW_THRESHOLD,
                   pad: float = 0.1, join: float = 0.5) -> list[dict]:
    """Scored lines -> review segments. Overlapping flagged lines (a transcript sentence and its
    subtitle cue) become one segment; transcript timing wins because it follows the audio."""
    flagged = []
    for k, (ln, sc) in enumerate(zip(lines, scores)):
        if sc >= review_threshold:
            flagged.append(dict(ln, score=float(sc), raw=float(raw_scores[k]) if raw_scores is not None else float(sc)))
    flagged.sort(key=lambda x: x["start"])
    groups: list[list[dict]] = []
    for f in flagged:
        if groups and f["start"] <= max(x["end"] for x in groups[-1]) + join:
            groups[-1].append(f)
        else:
            groups.append([f])
    segs = []
    for g in groups:
        timed = [x for x in g if x["source"] == "transcript"] or g
        a = min(x["start"] for x in timed) - pad
        b = max(x["end"] for x in timed) + pad
        a = max(0.0, a)
        if duration:
            b = min(float(duration), b)
        if b <= a:
            continue
        best = max(g, key=lambda x: x["score"])
        sc = best["score"]
        confirmed = sc >= mute_threshold
        sources = sorted({x["source"] for x in g})
        quote = best["text"] if len(best["text"]) <= 200 else best["text"][:197] + "..."
        segs.append({
            "start": round(a, 3), "end": round(b, 3),
            "action": "mute" if confirmed else "keep",
            "suggested_action": "mute" if confirmed else "keep",
            "category": CATEGORY, "confidence": round(sc, 3),
            "reason": (f"crude sentence: \"{quote}\" ({LABEL} {sc:.2f}; {'+'.join(sources)})"
                       + ("" if confirmed else "; below the mute threshold, review only")),
            "label": quote,
            "confirmed": confirmed,
            "crude": {"score": round(sc, 3), "raw_score": round(best["raw"], 3), "sources": sources,
                      "lines": len(g)},
        })
    return segs


def merge_into_review(doc: dict, segs: list[dict], info: dict | None = None) -> dict:
    from .scenes import merge_into_review as _merge
    _merge(doc, segs, None)
    if info is not None:
        doc.setdefault("analysis", {})["crude"] = info
    return doc


# ------------------------------------------------------------------ pipeline
def detect(video: str | Path | None = None, words: list[dict] | None = None, cues: list[dict] | None = None,
           wordlist: str | None = None, tiers: list[str] | None = None, substitutions: str | None = None,
           device: str = "auto", duration: float | None = None, scorer: Scorer | None = None,
           log=sys.stderr, **params) -> dict:
    """Score transcript sentences (from Whisper words) and subtitle cues (read from the video
    when cues is None). Returns {"segments", "info"}."""
    from .subclean import SubstitutionMap
    from .wordlist import WordList
    t0 = time.time()
    timings = {}
    if cues is None and video is not None:
        from .scenes import _subtitle_sources
        print("[crude] reading subtitles", file=log, flush=True)
        srcs = _subtitle_sources(Path(video))
        full = [s for s in srcs if not s.get("forced")] or srcs
        src = max(full, key=lambda s: len(s["cues"])) if full else None
        cues = src["cues"] if src else []
        sub_origin = src["origin"] if src else None
    else:
        sub_origin = "given" if cues else None
    timings["subtitles_s"] = round(time.time() - t0, 2)
    lines = sentences_from_words(words or []) + lines_from_cues(cues or [])
    wl = WordList.load(wordlist, tiers) if (wordlist or tiers) else WordList.load()
    subs = SubstitutionMap.load(substitutions)
    soft = [soften(ln["text"], wl, subs) for ln in lines]
    t1 = time.time()
    if scorer is None:
        # CPU by default: a film's ~2-3k lines take seconds, and the GPU stays free for Whisper
        scorer = Scorer(device="cuda" if device == "cuda" else "cpu")
    timings["model_load_s"] = round(time.time() - t1, 2)
    t2 = time.time()
    print(f"[crude] scoring {len(lines)} lines", file=log, flush=True)
    sc = scorer.score(soft)
    raw = scorer.score([ln["text"] for ln in lines]) if params.get("keep_raw", True) else sc
    timings["score_s"] = round(time.time() - t2, 2)
    p = {"mute_threshold": MUTE_THRESHOLD, "review_threshold": REVIEW_THRESHOLD} | {
        k: v for k, v in params.items() if k in ("mute_threshold", "review_threshold")}
    segs = build_segments(lines, sc, raw, duration, **p)
    timings["elapsed_s"] = round(time.time() - t0, 2)
    info = {"model": f"{MODEL_REPO}@{MODEL_REVISION[:7]} (quantized)", "label": LABEL,
            "device": getattr(scorer, "device", "cpu"), "thresholds": p,
            "lines": {"transcript": sum(1 for x in lines if x["source"] == "transcript"),
                      "subtitles": sum(1 for x in lines if x["source"] == "subtitles")},
            "subtitles": sub_origin, "segments": len(segs),
            "muted": sum(1 for s in segs if s["action"] == "mute"),
            "timings": timings, "elapsed_s": timings["elapsed_s"]}
    return {"segments": segs, "info": info}
