"""Profanity / language detection with word-level timestamps."""
from __future__ import annotations

import re
import subprocess

import numpy as np
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from . import media
from .segments import clamp, merge
from .wordlist import WordList, normalize

TEXT_SUB_CODECS = {"subrip", "srt", "ass", "ssa", "mov_text", "webvtt", "text"}


@dataclass
class Word:
    start: float
    end: float
    text: str  # normalized
    raw: str
    prob: float = 1.0


# ---------------------------------------------------------------- subtitles
_TS = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})")


def _ts(s: str) -> float:
    m = _TS.search(s)
    if not m:
        raise ValueError(s)
    h = int(m.group(1) or 0)
    return h * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + int(m.group(4).ljust(3, "0")) / 1000


def parse_srt(text: str) -> list[tuple[float, float, str]]:
    text = text.replace("\r", "").replace("\ufeff", "")
    cues = []
    for block in re.split(r"\n\s*\n", text):
        lines = [l for l in block.split("\n") if l.strip()]
        idx = next((i for i, l in enumerate(lines) if "-->" in l), None)
        if idx is None:
            continue
        a, b = lines[idx].split("-->", 1)
        body = " ".join(lines[idx + 1:])
        body = re.sub(r"<[^>]+>|\{[^}]*\}", "", body)  # strip tags
        try:
            cues.append((_ts(a), (_ts(b)), body.strip()))
        except ValueError:
            continue
    return cues


def find_sidecar(video: Path) -> Path | None:
    """Look for <stem>.srt, <stem>.en.srt, <stem>.eng.srt ... next to the video."""
    stem = video.stem
    cands = []
    for p in sorted(video.parent.glob("*.srt")) + sorted(video.parent.glob("*.vtt")):
        if p.stem == stem:
            cands.insert(0, p)
        elif p.stem.startswith(stem + "."):
            lang = p.stem[len(stem) + 1:].lower()
            (cands.insert(0, p) if lang.split(".")[0] in ("en", "eng", "english") else cands.append(p))
    return cands[0] if cands else None


def extract_embedded(video: Path, index: int | None = None) -> str | None:
    subs = media.streams(video, "subtitle")
    text_subs = [s for s in subs if s.get("codec_name") in TEXT_SUB_CODECS]
    if not text_subs:
        return None
    if index is None:
        eng = [s for s in text_subs if s.get("tags", {}).get("language", "").lower() in ("eng", "en")]
        chosen = (eng or text_subs)[0]
    else:
        chosen = next((s for s in subs if s["index"] == index), None)
        if chosen is None:
            raise SystemExit(f"No stream with index {index}")
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "s.srt"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-map", f"0:{chosen['index']}",
                        "-c:s", "srt", str(out)], check=True)
        return out.read_text(encoding="utf-8", errors="replace")


def words_from_cues(cues: list[tuple[float, float, str]]) -> list[Word]:
    """Estimate word timing inside each cue by distributing cue duration over
    characters (subtitles carry no word timing)."""
    words: list[Word] = []
    for a, b, body in cues:
        toks = [t for t in body.split() if normalize(t)]
        if not toks:
            continue
        total = sum(len(t) + 1 for t in toks)
        dur = max(0.0, b - a)
        pos = 0
        for t in toks:
            w = len(t) + 1
            s = a + dur * pos / total
            e = a + dur * (pos + w) / total
            pos += w
            words.append(Word(s, e, normalize(t), t))
    return words


# ---------------------------------------------------------------- whisper
def _read_wav_mono16k(wav: Path):
    import wave
    with wave.open(str(wav), "rb") as w:
        data = w.readframes(w.getnframes())
    return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0


def extract_audio(video: Path, wav: Path, stream: int = 0) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-map", f"0:a:{stream}",
                    "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)], check=True)


def words_from_whisper(video: Path, model_name: str = "small", compute_type: str = "int8",
                       threads: int = 0, language: str | None = "en", beam_size: int = 5,
                       audio_stream: int = 0, vad: bool = True,
                       model_dir: str | None = None, device: str = "auto") -> tuple[list[Word], dict]:
    from faster_whisper import WhisperModel

    t0 = time.time()
    from .devices import pick
    dev = pick(device, "whisper")
    if dev == "cuda" and compute_type == "int8":
        compute_type = "int8_float16"  # fast on GPU, same memory class as int8
    try:
        model = WhisperModel(model_name, device=dev, compute_type=compute_type,
                             cpu_threads=threads, download_root=model_dir)
    except Exception as e:  # e.g. missing CUDA libs
        if dev == "cpu":
            raise
        print(f"warning: Whisper CUDA init failed ({e}); using CPU", file=sys.stderr)
        dev, compute_type = "cpu", "int8"
        model = WhisperModel(model_name, device="cpu", compute_type="int8",
                             cpu_threads=threads, download_root=model_dir)
    t_load = time.time() - t0
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "a.wav"
        extract_audio(video, wav, audio_stream)
        t1 = time.time()
        # pass samples directly: avoids faster-whisper's PyAV decode path, which breaks
        # with PyAV >= 17 (metadata_errors argument removed)
        audio = _read_wav_mono16k(wav)
        segs, info = model.transcribe(audio, language=language, beam_size=beam_size,
                                      word_timestamps=True, vad_filter=vad,
                                      condition_on_previous_text=False)
        words: list[Word] = []
        transcript = []
        for s in segs:
            transcript.append({"start": round(s.start, 3), "end": round(s.end, 3), "text": s.text.strip()})
            for w in s.words or []:
                n = normalize(w.word)
                # a token may contain several words joined by punctuation (e.g. "god-damn")
                parts = [p for p in re.split(r"[-\u2013\u2014]", w.word) if normalize(p)]
                if len(parts) > 1:
                    span = (w.end - w.start) / len(parts)
                    for k, p in enumerate(parts):
                        words.append(Word(w.start + k * span, w.start + (k + 1) * span, normalize(p), p, float(w.probability)))
                elif n:
                    words.append(Word(w.start, w.end, n, w.word.strip(), float(w.probability)))
        t_tx = time.time() - t1
    meta = {"model": model_name, "device": dev, "compute_type": compute_type, "language": info.language,
            "model_load_s": round(t_load, 2), "transcribe_s": round(t_tx, 2),
            "transcript": transcript}
    return words, meta


# ---------------------------------------------------------------- matching
def match_words(words: list[Word], wl: WordList, pad_before: float, pad_after: float) -> list[dict]:
    norm = [w.text for w in words]
    hits = []
    i = 0
    while i < len(words):
        m = wl.match_at(norm, i)
        if m:
            n, e = m
            first, last = words[i], words[i + n - 1]
            hits.append({
                "start": first.start - pad_before,
                "end": last.end + pad_after,
                "word_start": round(first.start, 3),
                "word_end": round(last.end, 3),
                "action": "mute",
                "reason": "profanity",
                "label": " ".join(w.raw for w in words[i:i + n]),
                "tier": e.tier,
                "matched": e.text,
                "confidence": round(min(w.prob for w in words[i:i + n]), 3),
            })
            i += n
        else:
            i += 1
    return hits


def detect(video: str | Path, source: str = "auto", sub_file: str | None = None,
           sub_index: int | None = None, model: str = "small", compute_type: str = "int8",
           threads: int = 0, language: str | None = "en", wordlist: str | None = None,
           tiers: list[str] | None = None, pad_before: float = 0.08, pad_after: float = 0.12,
           audio_stream: int = 0, vad: bool = True, log=sys.stderr, device: str = "auto",
           cross_check_subs: bool = True) -> dict:
    video = Path(video)
    dur = media.duration(video)
    wl = WordList.load(wordlist, tiers)
    t0 = time.time()
    meta: dict = {}
    used = None

    sub_text = None
    sub_origin = None
    if source in ("auto", "subs", "both", "whisper"):
        if sub_file:
            sub_text = Path(sub_file).read_text(encoding="utf-8", errors="replace")
            sub_origin = str(sub_file)
        else:
            sc = find_sidecar(video)
            if sc:
                sub_text = sc.read_text(encoding="utf-8", errors="replace")
                sub_origin = str(sc)
            else:
                sub_text = extract_embedded(video, sub_index)
                if sub_text is not None:
                    sub_origin = "embedded"

    if source == "subs" and sub_text is None:
        raise SystemExit("No sidecar or embedded text subtitles found; use --source whisper.")

    if source == "whisper" or (source == "auto" and sub_text is None) or source == "both":
        words, meta = words_from_whisper(video, model, compute_type, threads, language,
                                         audio_stream=audio_stream, vad=vad, device=device)
        used = "whisper"
    else:
        words = words_from_cues(parse_srt(sub_text or ""))
        used = "subtitles"
        meta = {"subtitles": sub_origin, "timing": "estimated (cue duration split by characters)"}

    hits = match_words(words, wl, pad_before, pad_after)
    merged = merge(hits, gap=0.05)
    merged = clamp(merged, dur)
    elapsed = time.time() - t0
    result = {
        "type": "profanity",
        "video": str(video),
        "duration": round(dur, 3),
        "source": used,
        "tiers": tiers or "default(strong,moderate,blasphemy)",
        "padding": {"before": pad_before, "after": pad_after},
        "elapsed_s": round(elapsed, 2),
        "segments": merged,
    }
    if used == "whisper":
        result["whisper"] = {k: v for k, v in meta.items() if k != "transcript"}
        result["transcript"] = meta["transcript"]
        result["words"] = [{"start": round(w.start, 3), "end": round(w.end, 3), "word": w.raw} for w in words]
    else:
        result["subtitles"] = meta
    if used == "whisper" and source in ("whisper", "auto", "both") and sub_text is not None and cross_check_subs:
        # Recall aid: subtitle cues that contain a listed word/phrase which Whisper did
        # not flag nearby become low-confidence mute suggestions for the reviewer.
        sw = words_from_cues(parse_srt(sub_text))
        sub_hits = clamp(merge(match_words(sw, wl, pad_before, pad_after)), dur)
        extra = []
        for h in sub_hits:
            near = any(m["start"] - 2.0 <= h["end"] and h["start"] <= m["end"] + 2.0 for m in merged)
            if not near:
                h = dict(h)
                h["confidence"] = 0.4
                h["subtitle_only"] = True
                extra.append(h)
        result_extra = {"subtitles": sub_origin, "segments": sub_hits, "added_from_subtitles": extra}
        merged = sorted(merged + extra, key=lambda x: x["start"])
    else:
        result_extra = None
    if result_extra is not None:
        result["subtitle_cross_check"] = result_extra
    result["segments"] = merged
    if source == "both" and sub_text is not None:
        # fast subtitle pass kept alongside for comparison / review
        sw = words_from_cues(parse_srt(sub_text))
        result["subtitle_pass"] = {"subtitles": sub_origin,
                                   "segments": clamp(merge(match_words(sw, wl, pad_before, pad_after)), dur)}
    return result
