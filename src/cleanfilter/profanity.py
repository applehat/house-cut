"""Profanity / language detection with word-level timestamps."""
from __future__ import annotations

import os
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
    cue: tuple[float, float] | None = None  # subtitle-derived words: the (shifted) cue span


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
            english = lang.split(".")[0] in ("en", "eng", "english") and "forced" not in lang.split(".")
            (cands.insert(0, p) if english else cands.append(p))
    return cands[0] if cands else None


def is_forced(stream: dict) -> bool:
    """A forced-subtitles track (disposition flag, or "forced" in the title)."""
    return bool((stream.get("disposition") or {}).get("forced")) or \
        "forced" in str((stream.get("tags") or {}).get("title") or "").lower()


def extract_embedded(video: Path, index: int | None = None) -> str | None:
    subs = media.streams(video, "subtitle")
    text_subs = [s for s in subs if s.get("codec_name") in TEXT_SUB_CODECS]
    if not text_subs:
        return None
    if index is None:
        eng = [s for s in text_subs if s.get("tags", {}).get("language", "").lower() in ("eng", "en")]
        pool = eng or text_subs
        # a FORCED track only has the foreign-language lines (Deadpool: 1 cue); prefer a full one
        full = [s for s in pool if not is_forced(s)]
        chosen = (full or pool)[0]
    else:
        chosen = next((s for s in subs if s["index"] == index), None)
        if chosen is None:
            raise SystemExit(f"No stream with index {index}")
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "s.srt"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-map", f"0:{chosen['index']}",
                        "-c:s", "srt", str(out)], check=True)
        return out.read_text(encoding="utf-8", errors="replace")


SPEECH_CHARS_PER_S = 13.0  # typical speaking rate, used to bound how long a cue's speech lasts


def words_from_cues(cues: list[tuple[float, float, str]], offsets=None, speech_rate: float | None = None
                    ) -> list[Word]:
    """Estimate word timing inside each cue by distributing cue duration over
    characters (subtitles carry no word timing).

    offsets: optional function t -> seconds to add to the cue times (see `estimate_sub_offsets`).
    speech_rate: characters per second; when set, the speech is assumed to start with the cue and
    last only as long as that rate needs (a cue stays on screen longer than it is spoken), so one
    word does not get stretched over a long cue. Each word carries its cue span in `cue`."""
    words: list[Word] = []
    for a, b, body in cues:
        toks = [t for t in body.split() if normalize(t)]
        if not toks:
            continue
        if offsets is not None:
            o = offsets(a)
            a, b = a + o, b + o
        total = sum(len(t) + 1 for t in toks)
        dur = max(0.0, b - a)
        if speech_rate:
            dur = min(dur, max(0.4, total / speech_rate))
        pos = 0
        for t in toks:
            w = len(t) + 1
            s = a + dur * pos / total
            e = a + dur * (pos + w) / total
            pos += w
            words.append(Word(s, e, normalize(t), t, 1.0, (a, b)))
    return words


def estimate_sub_offsets(cues: list[tuple[float, float, str]], words: list[Word], window: float = 300.0,
                         search: float = 6.0, min_votes: int = 6):
    """How far the subtitle file's clock is from the audio's, over the film.

    Releases differ by a second or two (D&W: the whole file was ~2 s early), so a subtitle-derived
    time can sit a full word or sentence away from where the word is spoken. For every content word
    (4+ letters) of every cue, the offsets to the same word heard by Whisper within +-`search` s vote
    in a histogram per `window`-second block; the peak (smoothed over 0.5 s) is the block's offset.
    Blocks with too few votes are interpolated from their neighbours (else 0).
    Returns a function t -> offset in seconds (add it to a cue time)."""
    import bisect
    heard: dict[str, list[float]] = {}
    for w in words:
        if len(w.text) >= 4:
            heard.setdefault(w.text, []).append(w.start)
    for v in heard.values():
        v.sort()
    bins: dict[int, dict[int, int]] = {}
    for a, b, body in cues:
        toks = [normalize(t) for t in body.split()]
        toks = [t for t in toks if len(t) >= 4]
        if not toks:
            continue
        per = (b - a) / max(1, len(toks))
        for k, t in enumerate(toks):
            lst = heard.get(t)
            if not lst:
                continue
            est = a + per * (k + 0.5)
            i = bisect.bisect_left(lst, est - search)
            while i < len(lst) and lst[i] <= est + search:
                blk = int(a // window)
                q = int(round((lst[i] - est) / 0.25))
                h = bins.setdefault(blk, {})
                h[q] = h.get(q, 0) + 1
                i += 1
    best: dict[int, float] = {}
    for blk, h in bins.items():
        smooth = {q: sum(h.get(q + d, 0) for d in (-1, 0, 1)) for q in range(-int(search / 0.25) - 1,
                                                                             int(search / 0.25) + 2)}
        q = max(smooth, key=lambda x: (smooth[x], -abs(x)))
        # a real offset stands out from the chance matches of common words
        if smooth[q] >= min_votes and smooth[q] >= 2.0 * (sum(h.values()) / max(1, len(smooth))) + 3:
            best[blk] = q * 0.25
    centers = sorted(best)

    def offset(t: float) -> float:
        """Linear between block centres (the offset usually drifts steadily: a frame-rate mismatch
        gave 0.25 s at the start and 5.75 s at the end of one film)."""
        if not centers:
            return 0.0
        x = t / window - 0.5
        if x <= centers[0]:
            return best[centers[0]]
        if x >= centers[-1]:
            return best[centers[-1]]
        j = bisect.bisect_right(centers, x)
        k0, k1 = centers[j - 1], centers[j]
        return best[k0] + (best[k1] - best[k0]) * (x - k0) / (k1 - k0)
    offset.estimates = best  # type: ignore[attr-defined]
    return offset


# ---------------------------------------------------------------- whisper
def _read_wav_mono16k(wav: Path):
    import wave
    with wave.open(str(wav), "rb") as w:
        data = w.readframes(w.getnframes())
    return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0


def extract_audio(video: Path, wav: Path, stream: int | None = None, log=sys.stderr,
                  channel: int | None = None) -> None:
    """16 kHz mono WAV of an audio stream. channel=N: that single channel only (e.g. 2 = front centre)."""
    if stream is None:
        stream = media.pick_audio_stream(video, log)
    mix = ["-af", f"pan=mono|c0=c{int(channel)}"] if channel is not None else ["-ac", "1"]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-map", f"0:a:{stream}",
                    "-vn", *mix, "-ar", "16000", "-c:a", "pcm_s16le", str(wav)], check=True)


def words_from_whisper(video: Path, model_name: str = "small", compute_type: str = "int8",
                       threads: int = 0, language: str | None = "en", beam_size: int = 5,
                       audio_stream: int | None = None, vad: bool = True,
                       model_dir: str | None = None, device: str = "auto",
                       duration: float | None = None, log=sys.stderr,
                       channel: int | None = None) -> tuple[list[Word], dict]:
    from faster_whisper import WhisperModel
    from .whispercpp import ProgressReporter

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
        extract_audio(video, wav, audio_stream, log, channel)
        t1 = time.time()
        # pass samples directly: avoids faster-whisper's PyAV decode path, which breaks
        # with PyAV >= 17 (metadata_errors argument removed)
        audio = _read_wav_mono16k(wav)
        segs, info = model.transcribe(audio, language=language, beam_size=beam_size,
                                      word_timestamps=True, vad_filter=vad,
                                      condition_on_previous_text=False)
        words: list[Word] = []
        transcript = []
        reporter = ProgressReporter("faster-whisper", model_name, duration or len(audio) / 16000.0, log)
        reporter.update(0.0, force=True)
        for s in segs:
            reporter.update(float(s.end))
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
        reporter.update(reporter.duration, force=True)
    meta = {"backend": "faster-whisper", "model": model_name, "device": dev, "compute_type": compute_type,
            "language": info.language, "vad": bool(vad),
            "model_load_s": round(t_load, 2), "transcribe_s": round(t_tx, 2),
            "transcript": transcript}
    return words, meta


BACKENDS = ("auto", "whispercpp", "faster-whisper")


def choose_backend(backend: str | None = None) -> dict:
    """Resolve the transcription backend and explain the choice.

    auto priority:
      1. faster-whisper (CTranslate2) on CUDA, when the GPU supports it (compute capability >= 5.3)
      2. whisper.cpp on CUDA, on any NVIDIA GPU (including sm_52 such as the Quadro M4000),
         when a CUDA whisper-cli build is installed
      3. faster-whisper on the CPU
    Returns {"requested", "backend", "device", "reason"}.
    """
    from . import devices, whispercpp
    b = (backend or os.environ.get("CLEANFILTER_WHISPER_BACKEND") or "auto").strip().lower()
    b = {"whisper.cpp": "whispercpp", "whisper-cpp": "whispercpp", "faster_whisper": "faster-whisper",
         "fasterwhisper": "faster-whisper"}.get(b, b)
    if b not in BACKENDS:
        raise SystemExit(f"Unknown whisper backend {backend!r}; choose from {', '.join(BACKENDS)}")
    gpu = devices.cuda_available()
    cc = devices.compute_capability()
    cc_s = f"{cc[0]}.{cc[1]}" if cc else "unknown"
    exe = whispercpp.binary()
    wcpp_cuda = bool(exe and whispercpp.binary_info(exe)["cuda_build"])
    if b == "auto":
        if devices.whisper_cuda_available():
            return {"requested": b, "backend": "faster-whisper", "device": "cuda",
                    "reason": f"NVIDIA GPU (compute capability {cc_s}) supports CTranslate2 CUDA (>= 5.3)"}
        if gpu and wcpp_cuda:
            why = (f"compute capability {cc_s} is below 5.3, so CTranslate2 has no GPU kernels"
                   if cc and cc < devices.MIN_CC_WHISPER else "CTranslate2 CUDA is not usable")
            return {"requested": b, "backend": "whispercpp", "device": "cuda",
                    "reason": f"NVIDIA GPU present but {why}; whisper.cpp CUDA build available"}
        if gpu and exe:
            reason = "NVIDIA GPU present but whisper-cli is a CPU-only build; faster-whisper on CPU"
        elif gpu:
            reason = "NVIDIA GPU present but whisper-cli not installed; faster-whisper on CPU"
        else:
            reason = "no NVIDIA GPU; faster-whisper on CPU"
        return {"requested": b, "backend": "faster-whisper", "device": "cpu", "reason": reason}
    if b == "whispercpp":
        if not exe:
            raise SystemExit("whisper.cpp backend requested but whisper-cli was not found")
        dev = "cuda" if (gpu and wcpp_cuda) else "cpu"
        return {"requested": b, "backend": b, "device": dev, "reason": "forced by --backend/UI"}
    dev = "cuda" if devices.whisper_cuda_available() else "cpu"
    return {"requested": b, "backend": "faster-whisper", "device": dev, "reason": "forced by --backend/UI"}


def resolve_backend(backend: str | None = None) -> str:
    return choose_backend(backend)["backend"]


def default_model(backend: str) -> str:
    """Model when --model is not given: $CLEANFILTER_WHISPER_MODEL, else large-v3-turbo for
    whisper.cpp and small for faster-whisper (CPU-friendly, the previous default)."""
    env = os.environ.get("CLEANFILTER_WHISPER_MODEL")
    if env:
        return env
    return "large-v3-turbo" if backend == "whispercpp" else "small"


# ---------------------------------------------------------------- matching
MAX_PHRASE_GAP = 1.2  # seconds of silence allowed between the words of a listed phrase


GAP_SLACK = 0.05     # a mute may run this far into the next word's start (timing error)
MIN_PAD_AFTER = 0.12  # but always keeps at least this much after the word


def pad_end(word_end: float, pad_after: float, next_start: float | None) -> float:
    """End of a mute: the word's end plus `pad_after`, but not past the start of the next word.

    Whisper.cpp word ends are the unreliable side (the next word starts where the heard word really
    stopped), so the long padding that covers a truncated word is cut off where the next word begins;
    that keeps neighbouring words audible. `next_start` is None at the end of the transcript."""
    end = word_end + pad_after
    if next_start is not None and next_start >= word_end - 1e-6:
        end = min(end, max(word_end + min(pad_after, MIN_PAD_AFTER), next_start + GAP_SLACK))
    return end


def match_words(words: list[Word], wl: WordList, pad_before: float, pad_after: float) -> list[dict]:
    norm = [w.text for w in words]
    hits = []
    i = 0
    while i < len(words):
        m = wl.match_at(norm, i)
        if m and any(words[i + k + 1].start - words[i + k].end > MAX_PHRASE_GAP for k in range(m[0] - 1)):
            m = None  # "Oh, ... (5 s) ... God.": two separate utterances, not the phrase
        if m:
            n, e = m
            first, last = words[i], words[i + n - 1]
            hits.append({
                "start": first.start - pad_before,
                "end": pad_end(last.end, pad_after, words[i + n].start if i + n < len(words) else None),
                "word_start": round(first.start, 3),
                "word_end": round(last.end, 3),
                "action": "mute",
                "reason": "profanity",
                "label": " ".join(w.raw for w in words[i:i + n]),
                "tier": e.tier,
                "matched": e.text,
                "confidence": round(min(w.prob for w in words[i:i + n]), 3),
                **({"cue_span": [round(first.cue[0], 3), round(last.cue[1], 3)]} if first.cue else {}),
            })
            i += n
        else:
            i += 1
    return hits


def _heard_nearby(h: dict, whisper_hits: list[dict], tol: float = 1.5) -> bool:
    """True when Whisper already flagged this subtitle hit's word.

    Subtitle times are approximate (the word could be anywhere in the cue, and the file may be a
    little out of sync), so the test is: a Whisper hit overlaps the cue's whole span widened by
    `tol` seconds, or any Whisper hit lies within `tol` of the estimated word time."""
    lo, hi = h["cue_span"] if "cue_span" in h else (h["start"], h["end"])
    lo, hi = min(lo, h["start"]), max(hi, h["end"])
    for m in whisper_hits:
        if m["start"] - tol <= hi and lo <= m["end"] + tol and m.get("matched") == h.get("matched"):
            return True  # the same listed word heard anywhere in (or just around) the cue
        if m["start"] - 1.0 <= h["end"] and h["start"] <= m["end"] + 1.0:
            return True  # some listed word heard right where the estimate puts this one
    return False


def union_centre_hits(primary: list[dict], centre: list[dict], tol: float = 1.0) -> list[dict]:
    """Hits of the centre-channel pass that the primary pass did not find: not the same listed word
    within `tol` seconds of a primary hit. Each is returned as a copy marked source="centre"."""
    new = []
    for h in centre:
        dup = any(m.get("matched") == h.get("matched") and m["start"] - tol <= h["end"]
                  and h["start"] <= m["end"] + tol for m in primary)
        if not dup:
            h = dict(h)
            h["source"] = "centre"
            new.append(h)
    return new


def thorough_pass(video: Path, stream: int, model: str, language: str | None, threads: int,
                  vad: bool, device: str, backend: str, wl, pad_before: float, pad_after: float,
                  dur: float, log) -> tuple[list[Word] | None, dict]:
    """Second transcription of the front-centre channel alone (dialogue is mixed there, music and
    effects mostly are not). Returns (words, info); words is None when the track has no centre."""
    lay = media.audio_layout(video, stream)
    info = {"layout": lay["layout"], "channels": lay["channels"]}
    if lay["centre"] is None:
        print(f"[thorough] audio stream {stream} is {lay['layout'] or lay['channels'] or '?'} "
              f"({lay['channels']} ch) with no centre channel; skipping the second pass",
              file=log, flush=True)
        info["skipped"] = "no centre channel"
        return None, info
    print(f"[thorough] second pass on the centre channel of {lay['layout']} ({lay['channels']} ch)",
          file=log, flush=True)
    t0 = time.time()
    if backend == "whispercpp":
        from . import whispercpp
        words, meta = whispercpp.transcribe(video, model, language=language, threads=threads,
                                            audio_stream=stream, vad=vad, device=device,
                                            duration=dur, log=log, channel=lay["centre"])
    else:
        words, meta = words_from_whisper(video, model, "int8", threads, language, audio_stream=stream,
                                         vad=vad, device=device, duration=dur, log=log,
                                         channel=lay["centre"])
    info["elapsed_s"] = round(time.time() - t0, 1)
    info["words"] = len(words)
    return words, info


def detect(video: str | Path, source: str = "auto", sub_file: str | None = None,
           sub_index: int | None = None, model: str = "small", compute_type: str = "int8",
           threads: int = 0, language: str | None = "en", wordlist: str | None = None,
           tiers: list[str] | None = None, pad_before: float = 0.08, pad_after: float = 0.12,
           audio_stream: int | None = None, vad: bool = True, log=sys.stderr, device: str = "auto",
           cross_check_subs: bool = True, backend: str | None = None,
           thorough: bool | None = None) -> dict:
    """thorough: also transcribe the centre channel alone (surround tracks) and union the hits.
    None = automatic: on when transcription runs on a GPU, off on CPU (it would double the time)."""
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
        choice = choose_backend(backend)
        be = choice["backend"]
        if not model or model == "auto":
            model = default_model(be)
        print(f"[whisper] backend={be} model={model} ({choice['reason']})", file=log, flush=True)
        if thorough is not False and audio_stream is None:
            audio_stream = media.pick_audio_stream(video, log)
        if be == "whispercpp":
            from . import whispercpp
            words, meta = whispercpp.transcribe(video, model, language=language, threads=threads,
                                                audio_stream=audio_stream, vad=vad, device=device,
                                                duration=dur, log=log)
        else:
            words, meta = words_from_whisper(video, model, compute_type, threads, language,
                                             audio_stream=audio_stream, vad=vad, device=device,
                                             duration=dur, log=log)
        meta["backend_requested"] = choice["requested"]
        meta["backend_reason"] = choice["reason"]
        used = "whisper"
    else:
        words = words_from_cues(parse_srt(sub_text or ""))
        used = "subtitles"
        meta = {"subtitles": sub_origin, "timing": "estimated (cue duration split by characters)"}

    hits = match_words(words, wl, pad_before, pad_after)
    merged = merge(hits, gap=0.05)
    merged = clamp(merged, dur)
    for h in merged:
        h["source"] = "whisper" if used == "whisper" else "subtitles"
    thorough_info = None
    if thorough is None:
        thorough = used == "whisper" and str(meta.get("device", "")).lower() in ("cuda", "gpu")
        if not thorough and used == "whisper":
            print("[thorough] off automatically (transcription ran on the CPU); pass --thorough to force it",
                  file=log, flush=True)
    if thorough:
        if used != "whisper":
            print("[thorough] needs a Whisper pass (not a subtitle-only analysis); skipping", file=log, flush=True)
            thorough_info = {"skipped": "no whisper pass"}
        else:
            cw, thorough_info = thorough_pass(video, audio_stream, model, language, threads, vad, device,
                                              be, wl, pad_before, pad_after, dur, log)
            if cw is not None:
                chits = clamp(merge(match_words(cw, wl, pad_before, pad_after), gap=0.05), dur)
                new = union_centre_hits(merged, chits)
                thorough_info.update({"centre_hits": len(chits), "added": len(new),
                                      "added_segments": new,
                                      "centre_words": [{"start": round(w.start, 3), "end": round(w.end, 3),
                                                        "word": w.raw} for w in cw]})
                print(f"[thorough] centre pass found {len(chits)} listed words, {len(new)} new", file=log, flush=True)
                merged = sorted(merged + new, key=lambda x: x["start"])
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
        result["whisper"]["elapsed_s"] = round(elapsed, 2)
        if dur:
            result["whisper"]["transcribe_s_per_min"] = round(float(meta.get("transcribe_s") or 0) / dur * 60, 2)
            result["whisper"]["elapsed_s_per_min"] = round(elapsed / dur * 60, 2)
        result["backend"] = meta.get("backend")
        result["model"] = meta.get("model")
        result["device"] = meta.get("device")
        result["transcript"] = meta["transcript"]
        result["words"] = [{"start": round(w.start, 3), "end": round(w.end, 3), "word": w.raw} for w in words]
    else:
        result["subtitles"] = meta
    if used == "whisper" and source in ("whisper", "auto", "both") and sub_text is not None and cross_check_subs:
        # Recall aid: subtitle cues that contain a listed word/phrase which Whisper did
        # not flag nearby become low-confidence mute suggestions for the reviewer.
        cues = parse_srt(sub_text)
        offsets = estimate_sub_offsets(cues, words)
        sw = words_from_cues(cues, offsets, SPEECH_CHARS_PER_S if offsets.estimates else None)
        sub_hits = clamp(merge(match_words(sw, wl, pad_before, pad_after)), dur)
        extra = []
        for h in sub_hits:
            if not _heard_nearby(h, merged):
                h = dict(h)
                h.pop("cue_span", None)
                h["confidence"] = 0.4
                h["subtitle_only"] = True
                h["source"] = "subtitles"
                extra.append(h)
        for h in sub_hits:
            h.pop("cue_span", None)
        result_extra = {"subtitles": sub_origin, "segments": sub_hits, "added_from_subtitles": extra,
                        "clock_offsets_s": {str(k): v for k, v in sorted(getattr(offsets, "estimates", {}).items())}}
        merged = sorted(merged + extra, key=lambda x: x["start"])
    else:
        result_extra = None
    if thorough_info is not None:
        result["thorough"] = thorough_info
    if result_extra is not None:
        result["subtitle_cross_check"] = result_extra
    for s in merged:
        s.pop("cue_span", None)
    result["segments"] = merged
    if source == "both" and sub_text is not None:
        # fast subtitle pass kept alongside for comparison / review
        sw = words_from_cues(parse_srt(sub_text))
        sp = clamp(merge(match_words(sw, wl, pad_before, pad_after)), dur)
        for s in sp:
            s.pop("cue_span", None)
        result["subtitle_pass"] = {"subtitles": sub_origin, "segments": sp}
    return result
