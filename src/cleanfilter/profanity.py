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


SDH_TAGS = ("sdh", "hi", "cc", "hoh")


def find_sidecar(video: Path) -> Path | None:
    """Look for <stem>.srt, <stem>.en.srt, <stem>.eng.srt ... next to the video. English beats other
    languages, and an SDH / hearing-impaired file (<stem>.en.sdh.srt, <stem>.en.hi.srt) beats a plain
    one: SDH subtitles are the closest to verbatim. Forced-only files are last."""
    stem = video.stem
    cands = []
    for p in sorted(video.parent.glob("*.srt")) + sorted(video.parent.glob("*.vtt")):
        if p.stem == stem:
            cands.append((1, p))
        elif p.stem.startswith(stem + "."):
            tags = p.stem[len(stem) + 1:].lower().split(".")
            english = tags[0] in ("en", "eng", "english")
            if "forced" in tags:
                rank = 4
            elif english:
                rank = 0 if any(t in SDH_TAGS for t in tags[1:]) else 1
            else:
                rank = 3
            cands.append((rank, p))
    cands.sort(key=lambda c: c[0])
    return cands[0][1] if cands else None


def is_sdh(stream: dict) -> bool:
    title = str((stream.get("tags") or {}).get("title") or "").lower()
    return bool((stream.get("disposition") or {}).get("hearing_impaired")) or \
        any(k in title for k in ("sdh", "hearing", "deaf", "cc"))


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
        # a FORCED track only has the foreign-language lines (Deadpool: 1 cue); prefer a full one,
        # and an SDH one among those (closest to verbatim)
        full = [s for s in pool if not is_forced(s)]
        sdh = [s for s in full if is_sdh(s)]
        chosen = (sdh or full or pool)[0]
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
    Returns a function t -> offset in seconds (add it to a cue time).

    Whole phrases are tried first (subclock): they follow a clock up to 20 s off, where the single words
    below stop at `search` (a file 8 s off at the end was read as 5.75 s)."""
    import bisect
    from . import subclock
    clock = subclock.measure(cues, [(w.start, w.text) for w in words])
    if clock is not None:
        last = max(c[0] for c in cues)
        return offsets_from({k: round(clock((k + 0.5) * window), 2) for k in range(int(last // window) + 1)}, window)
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
    return offsets_from(best, window)


def offsets_from(best: dict[int, float], window: float = 300.0):
    """Offset function t -> seconds from per-block estimates (also as saved in a review: clock_offsets_s)."""
    import bisect
    best = {int(k): float(v) for k, v in best.items()}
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


def detect_language_fw(wav: Path, model_name: str = "small") -> tuple[str | None, float]:
    """Language detection with faster-whisper (CPU, int8), for installs without whisper.cpp."""
    from faster_whisper import WhisperModel
    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    lang, prob, _all = model.detect_language(_read_wav_mono16k(wav))
    return lang, float(prob)


def words_from_whisper(video: Path, model_name: str = "small", compute_type: str = "int8",
                       threads: int = 0, language: str | None = "en", beam_size: int = 5,
                       audio_stream: int | None = None, vad: bool = True,
                       model_dir: str | None = None, device: str = "auto",
                       duration: float | None = None, log=sys.stderr,
                       channel: int | None = None, wav: Path | None = None) -> tuple[list[Word], dict]:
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
        if wav is None:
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
                "end": last.end + pad_after,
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
                  dur: float, log, wav: Path | None = None) -> tuple[list[Word] | None, dict]:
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
                                            duration=dur, log=log, channel=lay["centre"], wav=wav)
    else:
        words, meta = words_from_whisper(video, model, "int8", threads, language, audio_stream=stream,
                                         vad=vad, device=device, duration=dur, log=log,
                                         channel=lay["centre"], wav=wav)
    info["elapsed_s"] = round(time.time() - t0, 1)
    info["words"] = len(words)
    return words, info


def detect(video: str | Path, source: str = "auto", sub_file: str | None = None,
           sub_index: int | None = None, model: str = "small", compute_type: str = "int8",
           threads: int = 0, language: str | None = "en", wordlist: str | None = None,
           tiers: list[str] | None = None, pad_before: float = 0.08, pad_after: float = 0.40,
           audio_stream: int | None = None, vad: bool = True, log=sys.stderr, device: str = "auto",
           cross_check_subs: bool = True, backend: str | None = None,
           thorough: bool | None = None, mode: str | None = None, close_pass: bool | None = None,
           audio_dir: str | Path | None = None, reuse: dict | None = None) -> dict:
    """reuse: the saved words of an earlier full analysis of this file (see detect_close): nothing is
    transcribed again, the word list is applied to what was heard then.

    thorough: also transcribe the centre channel alone (surround tracks) and union the hits.
    None = automatic: on when transcription runs on a GPU, off on CPU (it would double the time).

    close_pass (default on): subtitles first, every listed word timed by a close look at the audio
    around it (closepass.py); mode "full" (default) adds a whole-film Whisper pass for words the
    subtitles omit, "guided" transcribes only around the subtitle cues. close_pass=False is the
    earlier behaviour (Whisper word times, subtitle-only words as estimated suggestions).
    audio_dir: where the film is decoded to when its audio cannot be kept (audiocache.py), for a later step."""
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

    if close_pass is None:
        close_pass = os.environ.get("CLEANFILTER_CLOSE_PASS", "1").strip().lower() not in ("0", "false", "no", "off")
    mode = (mode or default_mode()).strip().lower()
    if mode not in MODES:
        raise SystemExit(f"Unknown mode {mode!r}; choose from {', '.join(MODES)}")
    if close_pass and source in ("whisper", "auto", "both"):
        try:
            return detect_close(video, sub_text=sub_text, sub_origin=sub_origin, mode=mode, wl=wl,
                                backend=backend, model=model, language=language, threads=threads, vad=vad,
                                device=device, audio_stream=audio_stream, thorough=thorough, dur=dur,
                                tiers=tiers, log=log, audio_dir=audio_dir, reuse=reuse)
        except (subprocess.CalledProcessError, OSError) as e:
            print(f"warning: the close pass could not decode the audio ({e}); using Whisper word times",
                  file=log, flush=True)

    if source == "whisper" or (source == "auto" and sub_text is None) or source == "both":
        choice = choose_backend(backend)
        be = choice["backend"]
        if not model or model == "auto":
            model = default_model(be)
        print(f"[whisper] backend={be} model={model} ({choice['reason']})", file=log, flush=True)
        if audio_stream is None:
            audio_stream = media.pick_audio_stream(video, log, language)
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
    if used == "whisper":
        try:
            result["audio"] = {"stream": audio_stream, "language": language,
                               "tracks": [{k: t[k] for k in ("index", "codec", "channels", "layout", "tag", "language",
                                                             "probability", "source")}
                                          for t in media.audio_languages(video)]}
        except Exception:
            result["audio"] = {"stream": audio_stream, "language": language}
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


# ---------------------------------------------------------------- close pass (subtitles first)
MODES = ("full", "guided")


def default_mode() -> str:
    m = (os.environ.get("CLEANFILTER_PROFANITY_MODE") or "full").strip().lower()
    return m if m in MODES else "full"


def _guided_offsets(audio, cues, wl, backend: str, model: str, language, device, log):
    """Guided mode has no whole-film transcription to estimate the subtitle clock from: transcribe
    the centre channel around every cue with a listed word (+-4 s, before any clock correction) and
    estimate the offset from those words. Returns (offset function, words)."""
    from . import closepass
    raw = closepass.subtitle_targets(cues, wl, None)
    groups = closepass.group_targets(raw)
    wins = [(max(0.0, g.a - closepass.WIN_MARGIN_A - 2.0), min(audio.duration, g.b + closepass.WIN_MARGIN_A + 2.0),
             "fc") for g in groups]
    res = closepass.whisper_windows(audio, wins, backend=backend, model=model, language=language or "en",
                                    device=device, log=log)
    words = sorted((w for ws in res for w in ws), key=lambda w: w.start)
    # windows cover a fraction of the film: fewer votes per block than a whole transcription
    return estimate_sub_offsets(cues, words, min_votes=4), words


def detect_close(video: Path, *, sub_text: str | None, sub_origin: str | None, mode: str, wl: WordList,
                 backend: str | None, model: str | None, language: str | None, threads: int, vad: bool,
                 device: str, audio_stream: int | None, thorough: bool | None, dur: float, tiers,
                 log=sys.stderr, audio_dir: str | Path | None = None, reuse: dict | None = None) -> dict:
    """Subtitles-first detection with close-pass timing (see closepass.py).

    reuse: an earlier result of this function for the same file (its "words", "centre_words", "whisper",
    "transcript", "thorough" and close_pass "targets"). The film is not transcribed again: the word list is
    applied to the saved words and the subtitles, words that already have a timing keep it, and only new
    ones are timed on the audio (which is decoded only then).

    mode "full": a whole-film Whisper pass (and the centre-channel pass) finds listed words the
    subtitles do not have; "guided": only the windows around subtitle cues with listed words are
    transcribed (faster; misses words the subtitles omit). Without subtitles the mode is always full."""
    from . import closepass
    t0 = time.time()
    choice = choose_backend(backend)
    be = choice["backend"]
    if not model or model == "auto":
        model = default_model(be)
    if audio_stream is None:
        audio_stream = media.pick_audio_stream(video, log)
    lay = media.audio_layout(video, audio_stream)
    cues = parse_srt(sub_text) if sub_text else None
    if cues is not None and not cues:
        cues = None
    if cues is None:
        mode = "full"
    if reuse and (mode != "full" or not reuse.get("words")):
        reuse = None
    print(f"[profanity] subtitles-first analysis, mode={mode}, subtitles={sub_origin or 'none'}, "
          f"backend={be} model={model} ({choice['reason']})", file=log, flush=True)
    timings: dict = {}
    # the decoded WAVs are memory-mapped; Windows cannot delete a mapped file, so the maps are closed
    # before the folder goes (and a leftover temp file never throws the finished analysis away)
    with tempfile.TemporaryDirectory(prefix="cleanfilter-prof-", ignore_cleanup_errors=True) as td:
        def decode():
            t = time.time()
            au = closepass.FilmAudio.decode(video, audio_stream, lay["centre"], Path(audio_dir or td), log)
            timings["decode_s"] = round(time.time() - t, 1)
            return au

        def saved(key):
            return [Word(float(w["start"]), float(w["end"]), normalize(str(w["word"])), str(w["word"]), 1.0)
                    for w in reuse[key]]

        audio = None if reuse else decode()     # with saved words the audio is needed only to time new ones
        cw = None
        words: list[Word] = []
        meta: dict = {}
        hits: list[dict] = []
        thorough_info = None
        if mode == "full":
            t1 = time.time()
            if reuse:
                words = saved("words")
                meta = {**(reuse.get("whisper") or {}), "transcript": reuse.get("transcript", []), "reused": True}
                print(f"[profanity] using the saved transcript ({len(words)} words); nothing is transcribed again",
                      file=log, flush=True)
            elif be == "whispercpp":
                from . import whispercpp
                words, meta = whispercpp.transcribe(video, model, language=language, threads=threads,
                                                    audio_stream=audio_stream, vad=vad, device=device,
                                                    duration=dur, log=log, wav=audio.mix_path)
            else:
                words, meta = words_from_whisper(video, model, "int8", threads, language, audio_stream=audio_stream,
                                                 vad=vad, device=device, duration=dur, log=log, wav=audio.mix_path)
            timings["long_pass_s"] = round(time.time() - t1, 1)
            hits = match_words(words, wl, 0.0, 0.0)
            for h in hits:
                h["source"] = "whisper"
            if thorough is None:
                thorough = str(meta.get("device", "")).lower() in ("cuda", "gpu")
            if thorough:
                t1 = time.time()
                if reuse:
                    cw = saved("centre_words") if reuse.get("centre_words") else None
                    thorough_info = ({**(reuse.get("thorough") or {}), "reused": True} if cw is not None else
                                     {"skipped": "the saved analysis has no dialogue-channel words"})
                else:
                    cw, thorough_info = thorough_pass(video, audio_stream, model, language, threads, vad, device, be,
                                                      wl, 0.0, 0.0, dur, log, wav=audio.fc_path)
                if cw is not None:
                    chits = match_words(cw, wl, 0.0, 0.0)
                    new = union_centre_hits(hits, chits)
                    thorough_info.update({"centre_hits": len(chits), "added": len(new)})
                    hits = sorted(hits + new, key=lambda h: h["start"])
                timings["centre_pass_s"] = round(time.time() - t1, 1)
        # subtitle targets, corrected for the subtitle file's clock
        offsets, prior = None, None
        targets: list = []
        if cues is not None:
            t1 = time.time()
            if mode == "full":
                offsets = estimate_sub_offsets(cues, words)
            else:
                offsets, prior = _guided_offsets(audio, cues, wl, be, model, language, device, log)
            timings["clock_s"] = round(time.time() - t1, 1)
            targets = closepass.subtitle_targets(cues, wl, offsets)
        rest = closepass.attach_heard(targets, hits)
        targets += closepass.whisper_targets(rest, len(targets))
        print(f"[closepass] {sum(1 for t in targets if t.origin == 'subtitles')} listed words in the subtitles, "
              f"{len(rest)} more heard only by Whisper", file=log, flush=True)
        todo = targets
        if reuse:
            old = {(round(float(o["expect"][0]), 2), round(float(o["expect"][1]), 2), o.get("label")): o
                   for o in (reuse.get("close_pass") or {}).get("targets", []) if o.get("timing") and "reason" in o}
            todo = []
            for t in targets:
                o = old.get((round(t.expect[0], 2), round(t.expect[1], 2), t.label))
                if o and o.get("matched") == t.entry and o.get("mute") and o["mute"][0] is not None:
                    t.timing, t.reason, t.evidence = o["timing"], o["reason"], o.get("evidence") or {}
                    t.word = tuple(o["word"]) if o.get("word") else None
                    t.start, t.end = o["mute"]
                else:
                    todo.append(t)
            print(f"[closepass] {len(targets) - len(todo)} words keep their timing from the saved analysis, "
                  f"{len(todo)} to time", file=log, flush=True)
        if audio is None and (todo or audio_dir):
            audio = decode()
        info = (closepass.locate(todo, audio, wl, backend=be, model=model, language=language or "en",
                                 device=device, long_words=words or None, cues=cues, offsets=offsets,
                                 prior_words=prior, log=log) if todo else {"targets": 0, "elapsed_s": 0.0})
        if reuse:
            info["reused_timings"] = len(targets) - len(todo)
        timings["close_pass_s"] = info.get("elapsed_s")
        if audio is not None:
            audio.close()
    for t in targets:
        if t.origin == "subtitles" and t.heard is not None:
            t.origin = "whisper"  # heard by the long pass and in the subtitles: the usual case
    targets, dups = closepass.drop_duplicates(targets)
    segs = closepass.segments(targets, dur)
    runs_info = None
    if cues is not None:
        segs, runs_info = closepass.find_runs(segs, cues, offsets)
    merged = closepass.merge_segments(segs)
    merged = clamp(merged, dur)
    rec = closepass.reconcile(targets, merged)
    elapsed = time.time() - t0
    from collections import Counter
    result = {
        "type": "profanity", "video": str(video), "duration": round(dur, 3),
        "source": "whisper" if mode == "full" else "subtitles+close-pass",
        "mode": mode, "tiers": tiers or "default(strong,moderate,blasphemy)",
        "padding": {"before": closepass.PAD_BEFORE, "after": closepass.PAD_AFTER, "note": "pinned words; "
                    "bracketed words are muted between their neighbours, unpinned ones over the line"},
        "elapsed_s": round(elapsed, 2), "segments": merged,
        "close_pass": {"mode": mode, "subtitles": sub_origin, "audio_stream": audio_stream,
                       "layout": lay.get("layout"), "timings": timings, **info,
                       "timing_counts": dict(Counter(t.timing for t in targets)),
                       "clock_offsets_s": {str(k): v for k, v in sorted((getattr(offsets, "estimates", None) or {}).items())},
                       "runs": runs_info, "reconcile": rec,
                       "dropped_duplicates": [{"id": t.id, "label": t.label, "heard": t.heard, "note": t.reason}
                                              for t in dups],
                       "targets": [{"id": t.id, "label": t.label, "matched": t.entry, "origin": t.origin,
                                    "expect": [round(t.expect[0], 3), round(t.expect[1], 3)],
                                    "timing": t.timing, "word": list(t.word) if t.word else None,
                                    "mute": [t.start, t.end], "reason": t.reason, "evidence": t.evidence}
                                   for t in targets]},
    }
    if mode == "full":
        result["whisper"] = {k: v for k, v in meta.items() if k != "transcript"}
        result["whisper"].update({"backend_requested": choice["requested"], "backend_reason": choice["reason"],
                                  "elapsed_s": round(elapsed, 2)})
        if dur:
            result["whisper"]["transcribe_s_per_min"] = round(float(meta.get("transcribe_s") or 0) / dur * 60, 2)
            result["whisper"]["elapsed_s_per_min"] = round(elapsed / dur * 60, 2)
        result["backend"], result["model"], result["device"] = meta.get("backend"), meta.get("model"), meta.get("device")
        result["transcript"] = meta.get("transcript", [])
        result["words"] = [{"start": round(w.start, 3), "end": round(w.end, 3), "word": w.raw} for w in words]
        if cw is not None:
            result["centre_words"] = [{"start": round(w.start, 3), "end": round(w.end, 3), "word": w.raw} for w in cw]
        if reuse:
            result["reused_transcript"] = True
        if thorough_info is not None:
            result["thorough"] = thorough_info
    else:
        result["backend"], result["model"] = be, model
    if rec["unmuted"]:
        print(f"[closepass] WARNING: {len(rec['unmuted'])} subtitle words have no mute", file=log, flush=True)
    print(f"[closepass] {rec['subtitle_words']} subtitle words: {rec['pinned']} timed to the word, "
          f"{rec['line']} muted over the line; {len(merged)} segments in {elapsed:.0f}s", file=log, flush=True)
    return result
