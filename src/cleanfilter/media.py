"""Small ffprobe/ffmpeg helpers."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path


def require_tools() -> None:
    for t in ("ffmpeg", "ffprobe"):
        if not shutil.which(t):
            raise SystemExit(f"{t} not found on PATH; install FFmpeg first.")


def probe(path: str | Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout
    return json.loads(out)


def duration(path: str | Path) -> float:
    info = probe(path)
    d = info.get("format", {}).get("duration")
    if d is None:
        for s in info.get("streams", []):
            if s.get("duration"):
                d = s["duration"]
                break
    return float(d) if d is not None else 0.0


def streams(path: str | Path, kind: str) -> list[dict]:
    return [s for s in probe(path).get("streams", []) if s.get("codec_type") == kind]


_LOSSLESS = {"truehd", "mlp", "flac", "pcm_s16le", "pcm_s24le", "pcm_s16be", "pcm_s24be", "pcm_bluray"}
_NOT_MAIN = ("commentary", "description", "descriptive", "narrat", "visually impaired")


# ISO 639-2 (and a few English names) -> the two-letter code Whisper uses
LANG_CODES = {
    "eng": "en", "english": "en", "rus": "ru", "russian": "ru", "fre": "fr", "fra": "fr", "french": "fr",
    "ger": "de", "deu": "de", "german": "de", "spa": "es", "spanish": "es", "ita": "it", "italian": "it",
    "por": "pt", "portuguese": "pt", "jpn": "ja", "japanese": "ja", "kor": "ko", "korean": "ko",
    "chi": "zh", "zho": "zh", "chinese": "zh", "dut": "nl", "nld": "nl", "dutch": "nl", "pol": "pl", "polish": "pl",
    "cze": "cs", "ces": "cs", "czech": "cs", "hun": "hu", "hungarian": "hu", "tur": "tr", "turkish": "tr",
    "swe": "sv", "swedish": "sv", "nor": "no", "dan": "da", "danish": "da", "fin": "fi", "finnish": "fi",
    "ukr": "uk", "ukrainian": "uk", "ara": "ar", "arabic": "ar", "heb": "he", "hebrew": "he", "hin": "hi",
    "hindi": "hi", "tha": "th", "gre": "el", "ell": "el", "greek": "el", "rum": "ro", "ron": "ro", "bul": "bg",
}
_ISO2 = {v: k for k, v in LANG_CODES.items() if len(k) == 3}
_ISO2.update({"en": "eng", "fr": "fre", "de": "ger", "zh": "chi", "nl": "dut", "cs": "cze", "el": "gre", "ro": "rum"})
SAMPLE_SECONDS = 30.0


def lang_code(tag: str | None) -> str | None:
    """Two-letter language code of a stream tag ('eng', 'en', 'English'); None if empty/'und'/unknown."""
    t = (tag or "").strip().lower()
    if t in ("", "und", "unknown", "mis", "mul", "zxx"):
        return None
    if t in LANG_CODES:
        return LANG_CODES[t]
    if len(t) == 2 and t.isalpha():
        return t
    return None


def iso639_2(code: str | None) -> str | None:
    """Three-letter code for writing a language tag into a container ('en' -> 'eng')."""
    c = (code or "").lower()
    return _ISO2.get(c) or (c if len(c) == 3 else None)


def _cache_file() -> Path:
    try:
        from .cli import config_dir
        return config_dir() / "audio-languages.json"
    except Exception:
        return Path("audio-languages.json")


def _cache_key(path: Path, n: int) -> str:
    st = path.stat()
    return f"{path.resolve()}|{st.st_size}|{int(st.st_mtime)}|{n}"


def detect_language_of(path: str | Path, stream: int, dur: float, log=None) -> tuple[str | None, float, dict]:
    """Spoken language of the stream-th audio stream: Whisper's language detection on 30 s samples taken
    through the film. A single sample can mislead (an English song or a scene left in English on a dub),
    so samples at 50% and 25% must agree, each with probability >= 0.9, else up to five more are taken and
    the language with the largest summed probability wins. On a short clip the samples would be (nearly) the
    same stretch of sound again and again: one that starts within 10 s of an earlier one is left out (a film
    of 100 s or more has all seven). Returns (code, share of the summed probability, {code: samples})."""
    import tempfile
    from collections import defaultdict
    weight: dict[str, float] = defaultdict(float)
    votes: dict[str, int] = defaultdict(int)
    n = 0
    starts: list[float] = []
    for frac in (0.5, 0.25, 0.75, 0.15, 0.85, 0.35, 0.65):
        start = max(0.0, dur * frac - SAMPLE_SECONDS / 2)
        if any(abs(start - s) < 9.99 for s in starts):
            continue
        starts.append(start)
        with tempfile.TemporaryDirectory(prefix="cleanfilter-lang-") as td:
            wav = Path(td) / "s.wav"
            r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.2f}", "-t", f"{SAMPLE_SECONDS}",
                                "-i", str(path), "-map", f"0:a:{stream}", "-vn", "-ac", "1", "-ar", "16000",
                                "-c:a", "pcm_s16le", str(wav)], capture_output=True)
            if r.returncode != 0 or not wav.exists() or wav.stat().st_size < 32000:
                continue
            lang, prob = _whisper_language(wav, log)
        if not lang:
            continue
        n += 1
        weight[lang] += prob
        votes[lang] += 1
        if n == 2 and len(votes) == 1 and weight[lang] / 2 >= 0.9:
            break  # two samples, same language, both sure
    if not weight:
        return None, 0.0, {}
    best = max(weight, key=weight.get)
    return best, weight[best] / sum(weight.values()), dict(votes)


def _whisper_language(wav: Path, log) -> tuple[str | None, float]:
    from . import whispercpp
    if whispercpp.binary():
        return whispercpp.detect_language(wav, log=log or sys.stderr)
    from . import profanity
    return profanity.detect_language_fw(wav)


def audio_languages(path: str | Path, log=None, detect: bool = True) -> list[dict]:
    """One entry per audio stream: {"index", "codec", "channels", "layout", "tag", "language", "probability",
    "source"}. `language` comes from the stream's tag, else (detect=True) from Whisper's language detection on a
    sample of the track; the detection is cached in the config folder (audio-languages.json), keyed by file
    path, size and modification time. source: "tag", "detected" or "unknown"."""
    path = Path(path)
    auds = streams(path, "audio")
    out = []
    cache = None
    for i, s in enumerate(auds):
        tags = {k.lower(): str(v) for k, v in (s.get("tags") or {}).items()}
        li = layout_of(s)
        e = {"index": i, "codec": s.get("codec_name"), "channels": li["channels"], "layout": li["layout"],
             "tag": tags.get("language"), "language": lang_code(tags.get("language")), "probability": None,
             "samples": None,
             "source": "tag" if lang_code(tags.get("language")) else "unknown"}
        if e["language"] is None and detect and len(auds) > 1:
            if cache is None:
                cf = _cache_file()
                try:
                    cache = json.loads(cf.read_text(encoding="utf-8"))
                except Exception:
                    cache = {}
            key = _cache_key(path, i)
            hit = cache.get(key)
            if hit is None:
                try:
                    dur = float(s.get("duration") or 0) or duration(path)
                    lang, prob, votes = detect_language_of(path, i, dur, log)
                except Exception as exc:  # no whisper at all: stay unknown
                    if log is not None:
                        print(f"[audio] language detection unavailable ({exc})", file=log, flush=True)
                    lang, prob = None, 0.0
                    hit = None
                else:
                    hit = {"language": lang, "probability": round(prob, 3), "samples": votes}
                    cache[key] = hit
                    try:
                        cf = _cache_file()
                        cf.parent.mkdir(parents=True, exist_ok=True)
                        cf.write_text(json.dumps(cache, indent=1), encoding="utf-8")
                    except OSError:
                        pass
            if hit and hit.get("language"):
                e.update({"language": hit["language"], "probability": hit.get("probability"),
                          "samples": hit.get("samples"), "source": "detected"})
        out.append(e)
    return out


def _is_bad_title(s: dict) -> bool:
    tags = {k.lower(): str(v).lower() for k, v in (s.get("tags") or {}).items()}
    disp = s.get("disposition") or {}
    return any(k in tags.get("title", "") for k in _NOT_MAIN) or bool(disp.get("comment")) or bool(disp.get("visual_impaired"))


def pick_audio_stream(path: str | Path, log=None, language: str | None = "en", detect: bool = True) -> int:
    """Index (among the audio streams) of the film's main soundtrack in `language` (None: any language).

    Skips commentary / audio-description tracks and tracks in another language, then prefers more
    channels, a lossless codec and a higher bit rate; ties go to the first. A track's language is its
    tag, or, when the tag is missing and there is more than one track, what Whisper hears in a sample of
    it (`audio_languages`). Needed because the first audio stream is not always the film: a Deadpool &
    Wolverine remux lists an untagged Russian dub first, the English TrueHD 7.1 mix second and an English
    AC3 third.
    """
    auds = streams(path, "audio")
    if len(auds) <= 1:
        return 0
    langs = audio_languages(path, log, detect=detect)
    want = lang_code(language) if language and language != "auto" else None

    def score(i_s):
        i, s = i_s
        lang = langs[i]["language"]
        foreign = bool(want and lang and lang != want)
        try:
            br = int(s.get("bit_rate") or 0)
        except ValueError:
            br = 0
        known = bool(want and lang == want)  # a track known to be in the wanted language beats an unknown one
        return (not _is_bad_title(s), not foreign, known, int(s.get("channels") or 0), s.get("codec_name") in _LOSSLESS, br, -i)

    best = max(enumerate(auds), key=score)[0]
    if log is not None and best != 0:
        s = auds[best]
        print(f"[audio] using audio stream {best} ({s.get('codec_name')} {s.get('channels')} ch, "
              f"{langs[best]['language'] or 'language unknown'}) instead of stream 0", file=log, flush=True)
    return best


def tracks_aligned(path: str | Path, a: int, b: int, dur: float | None = None) -> tuple[bool, float, float]:
    """Do two audio tracks carry the same programme at the same time? Cross-correlates 20 s mono samples
    from 25%, 50% and 75% of the film. Returns (ok, median lag in seconds, lowest peak correlation);
    ok needs |lag| <= 0.05 s and a correlation of at least 0.5 in every sample. A compatibility AC3 of
    the main mix passes; another mix, a dub or a track with a different offset does not."""
    import numpy as np
    dur = dur or duration(path)
    lags, peaks = [], []
    for frac in (0.25, 0.5, 0.75):
        start = max(0.0, dur * frac - 10)
        xs = []
        for idx in (a, b):
            raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{start:.2f}", "-t", "20", "-i", str(path),
                                  "-map", f"0:a:{idx}", "-vn", "-ac", "1", "-ar", "8000", "-f", "f32le", "-"],
                                 capture_output=True).stdout
            xs.append(np.frombuffer(raw, np.float32))
        n = min(len(xs[0]), len(xs[1]))
        if n < 8000:
            continue
        x, y = xs[0][:n] - xs[0][:n].mean(), xs[1][:n] - xs[1][:n].mean()
        nx, ny = float(np.linalg.norm(x)), float(np.linalg.norm(y))
        if nx < 1e-6 or ny < 1e-6:
            continue  # silent sample: no information
        size = 1 << (2 * n - 1).bit_length()
        cc = np.fft.irfft(np.fft.rfft(x, size) * np.conj(np.fft.rfft(y, size)), size)
        lim = 8000  # look at lags up to +-1 s
        cc = np.concatenate([cc[-lim:], cc[:lim + 1]])
        k = int(np.argmax(cc))
        lags.append((k - lim) / 8000.0)
        peaks.append(float(cc[k] / (nx * ny)))
    if not lags:
        return False, 0.0, 0.0
    lag = float(np.median(lags))
    return abs(lag) <= 0.05 and min(peaks) >= 0.5, round(lag, 3), round(min(peaks), 3)


def plan_audio_tracks(path: str | Path, language: str | None = "en", keep_other: bool = False, log=None) -> dict:
    """Which audio tracks the clean edition keeps. Mutes are timed to the dialogue of the analysed track,
    so a track can only be cleaned by them if it is the same programme in the same language.

    Returns {"main": index, "keep": [indices, main first], "dropped": [{"index", "reason"}], "tracks": audio_languages}.
    Kept besides the main track: tracks in the same (known) language that line up with it (a compatibility
    AC3 of the same mix). Dropped: other languages, unknown languages, commentary/description tracks,
    tracks that do not line up. keep_other=True keeps every track (the old behaviour)."""
    auds = streams(path, "audio")
    main = pick_audio_stream(path, log, language)
    langs = audio_languages(path, log)
    want = lang_code(language) if language and language != "auto" else None
    main_lang = langs[main]["language"] if langs else None
    if main_lang is None:
        main_lang = want
    keep, dropped = [main], []
    for i, s in enumerate(auds):
        if i == main:
            continue
        lang = langs[i]["language"]
        if keep_other:
            keep.append(i)
        elif _is_bad_title(s):
            dropped.append({"index": i, "reason": "commentary or description track"})
        elif lang is None:
            dropped.append({"index": i, "reason": "language unknown"})
        elif main_lang is not None and lang != main_lang:
            dropped.append({"index": i, "reason": f"language {lang} (the analysed track is {main_lang})"})
        else:
            ok, lag, peak = tracks_aligned(path, main, i)
            if ok:
                keep.append(i)
            else:
                dropped.append({"index": i, "reason": f"does not line up with the main track "
                                                      f"(offset {lag:+.2f} s, correlation {peak:.2f})"})
    if log is not None and dropped:
        for d in dropped:
            print(f"[audio] dropping audio stream {d['index']}: {d['reason']}", file=log, flush=True)
    return {"main": main, "keep": keep, "dropped": dropped, "tracks": langs, "language": main_lang}


# channel order of the layouts we can mute centre-aware (from `ffmpeg -layouts`); the front centre is
# always third
CHANNELS = {
    "3.0": "FL FR FC", "5.0": "FL FR FC BL BR", "5.0(side)": "FL FR FC SL SR",
    "5.1": "FL FR FC LFE BL BR", "5.1(side)": "FL FR FC LFE SL SR", "6.0": "FL FR FC BC SL SR",
    "6.1": "FL FR FC LFE BC SL SR", "7.0": "FL FR FC BL BR SL SR", "7.0(front)": "FL FR FC FLC FRC SL SR",
    "7.1": "FL FR FC LFE BL BR SL SR", "7.1(wide)": "FL FR FC LFE BL BR FLC FRC",
}


def layout_of(s: dict) -> dict:
    """Channel facts of an ffprobe audio stream dict: {"channels", "layout", "centre", "ffmpeg_layout"}.

    `centre` is the index of the front-centre channel in ffmpeg's channel order (always 2 when the
    layout has one: FL FR FC ...), or None for mono, stereo and layouts without a centre (2.1, 4.0,
    quad, 3.0(back), 6.0(front)). A surround stream whose layout is unnamed is assumed to be 5.1/7.1.
    `ffmpeg_layout` is a layout name usable in channelsplit/join (None when we cannot split it)."""
    n = int(s.get("channels") or 0)
    layout = str(s.get("channel_layout") or "")
    base = layout.split("(")[0]
    centre, name = None, None
    if layout and layout != "unknown":
        if layout in CHANNELS:
            centre, name = 2, layout
        elif base in ("3.0", "5.0", "5.1", "6.0", "6.1", "7.0", "7.1") and layout not in ("3.0(back)", "6.0(front)"):
            centre = 2  # a variant we cannot split by name: still known to have a centre (transcription)
    elif n in (6, 8):
        centre, name = 2, {6: "5.1", 8: "7.1"}[n]
    return {"channels": n, "layout": layout, "centre": centre, "ffmpeg_layout": name}


def audio_layout(path: str | Path, stream: int = 0) -> dict:
    """layout_of() for the stream-th audio stream of a file."""
    auds = streams(path, "audio")
    if not auds:
        return {"channels": 0, "layout": "", "centre": None, "ffmpeg_layout": None}
    return layout_of(auds[min(max(stream, 0), len(auds) - 1)])


_FILTER_FILE_OPT: str | None = None


def filter_complex_args(graph: str, limit: int = 6000) -> list[str]:
    """ffmpeg arguments for a -filter_complex graph. A long graph (a film with hundreds of mutes) does not
    fit on a command line (Windows allows about 32,000 characters in total), so it goes into a temporary
    file that ffmpeg reads; the file is removed when the program exits."""
    global _FILTER_FILE_OPT
    if len(graph) <= limit:
        return ["-filter_complex", graph]
    import atexit
    import os
    import tempfile
    if _FILTER_FILE_OPT is None:
        try:
            h = subprocess.run(["ffmpeg", "-hide_banner", "-h", "long"], capture_output=True, text=True).stdout
        except OSError:
            h = ""
        # ffmpeg up to 7.x has -filter_complex_script; later builds only -/filter_complex
        _FILTER_FILE_OPT = "-filter_complex_script" if ("-filter_complex_script" in h or not h) else "-/filter_complex"
    fd, name = tempfile.mkstemp(prefix="cleanfilter-graph-", suffix=".txt")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(graph)
    atexit.register(lambda p=name: os.path.exists(p) and os.remove(p))
    return [_FILTER_FILE_OPT, name]
