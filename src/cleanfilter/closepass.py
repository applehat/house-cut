"""Close pass: find exactly where each listed word is, in a short window of audio around it.

The long transcription of a whole film is good at *what* is said but its word times drift by up to
seconds around shouting, music and action (Deadpool & Wolverine: "Motherfucker!" put 2.5 s early,
"hell" 0.2 s late). Subtitles (SDH especially) are a near-verbatim record of what is said, timed to
the sentence. The close pass combines them:

* every listed word in the subtitles, and every listed word Whisper heard that the subtitles do not
  have, becomes a *target* with an expected place (the subtitle cue corrected for the subtitle
  file's clock offset, or Whisper's long-pass time);
* the audio around each target is decoded sample-accurately (once, from the start of the film) and
  looked at with independent methods:
    1. Whisper on the window, twice: once on the dialogue (centre) channel with a wide margin and once
       on the full mix with a narrower, offset-corrected window ("did the word get said here, and
       roughly when");
    2. CTC forced alignment of the known text (the cue, or what Whisper heard) with wav2vec2, on the
       centre channel and on the full mix ("exactly where are its letters");
    3. the energy envelope, to widen the aligned word to where its sound actually dies away;
* a word is *pinned* when the aligner places it confidently and a Whisper window heard the same word
  at the same place; the mute is the word (edges refined on the energy envelope) plus padding;
* the aligner's score for the listed word itself is often low (the model learnt on audiobooks, which
  have little swearing), but the ordinary words around it align with near certainty; a word that sits
  between two such *anchors* is *bracketed*: the whole gap between them is muted;
* a word the aligner puts in the same place (within 60 ms) whichever way the window around its cue
  is cut, on both channels, is *steady*, even when its score is low: against the truth set such a
  place was right every time, also where the Whisper windows disagreed with it by a second or more
  (the mute test sided with the aligner); the mute is that place plus a wider padding;
* otherwise the word is not guessed at: the whole span where it could be (the cue's span with a
  margin, joined with every place any method put it, trimmed only at anchors every channel agrees
  on) is muted and marked, so the reviewer sees "could not pin down the word; muting the line".

Every subtitle target ends up with a mute by construction (`reconcile` checks it).
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import tempfile
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import align
from .wordlist import WordList, normalize

SR = 16000

# ---- tunables (chosen from the truth set, see docs/reference/multipass-report.md "Close pass")
CTC_OK = 0.50          # aligner score (mean per-letter probability) to trust an alignment with Whisper's support
ANCHOR = 0.70          # a neighbouring word aligned at least this well bounds the listed word
MAX_ANCHOR_GAP = 1.5   # ... when it is at most this far from it (s)
MAX_BRACKET = 2.5      # longest gap between two anchors muted as "bracketed" (s)
BRACKET_PAD = 0.10     # padding into the anchor words (s)
AGREE_TOL = 1.0        # a Whisper window word this close to the aligned word supports it (s); short-window
                       # Whisper word times are often 0.5-1 s off, the aligner's are not
PAD_BEFORE = 0.20      # padding around a pinned word (s), on top of the energy-refined edges: the
PAD_AFTER = 0.20       # aligner's edges were up to 0.19 s late / 0.16 s early against the truth set
STEADY_RUNS = ((1.0, 1.0), (2.0, 0.5), (0.5, 2.0))  # cue window margins (before, after) for the steadiness check
STEADY_AGREE = 0.06    # aligner runs whose edges are this close agree (s)
STEADY_MIN = 5         # ... this many of the six (three windows x centre and mix) must agree
STEADY_SCORE = 0.10    # ... and the best of them must score at least this
STEADY_PAD = 0.25      # padding around a steady word (s)
LINE_MARGIN = 0.50     # margin around a cue span for a whole-line mute (s)
WIN_MARGIN_A = 4.0     # Whisper window A (centre channel): cue +- this much
WIN_MARGIN_B = (1.5, 1.0)  # Whisper window B (full mix): cue - [0], cue + [1], offset-corrected
CTC_MARGIN = 1.5       # aligner window: cue +- this much
MAX_GROUP = 24.0       # targets closer than this are looked at in one window (s)
GROUP_GAP = 3.0
RUN_MIN_WORDS = 3      # this many listed words ...
RUN_GAP = 2.0          # ... each starting within this long after the previous mute ends make a run
RUN_LOOSE = 0.5        # s of speech between timed words that is worth keeping: no run then
RUN_LINE_FRAC = 0.5    # or a line with 2+ listed words whose mutes cover this share of its time


# ------------------------------------------------------------------ audio
def _read_wav(path: Path) -> np.ndarray:
    """Memory-map the samples of a 16 kHz mono 16-bit WAV (a 2 h film is 230 MB per channel)."""
    import struct
    with open(path, "rb") as f:
        head = f.read(12)
        if head[:4] != b"RIFF" or head[8:12] != b"WAVE":
            raise ValueError(f"{path}: not a WAV file")
        fmt = None
        while True:
            ch = f.read(8)
            if len(ch) < 8:
                raise ValueError(f"{path}: no data chunk")
            cid, size = ch[:4], struct.unpack("<I", ch[4:])[0]
            if cid == b"fmt ":
                fmt = struct.unpack("<HHIIHH", f.read(16))
                f.seek(size - 16 + (size & 1), 1)
            elif cid == b"data":
                offset = f.tell()
                break
            else:
                f.seek(size + (size & 1), 1)
    if not fmt or fmt[1] != 1 or fmt[2] != SR or fmt[5] != 16:
        raise ValueError(f"{path}: expected 16 kHz mono 16-bit WAV")
    n = (Path(path).stat().st_size - offset) // 2
    return np.memmap(str(path), dtype=np.int16, mode="r", offset=offset, shape=(n,))


class FilmAudio:
    """The film's main audio track decoded once from the start (sample-accurate), as 16 kHz mono:
    the full mix and, when the track has one, the front-centre (dialogue) channel."""

    def __init__(self, mix: Path, fc: Path | None = None):
        self.mix_path, self._fc_path = Path(mix), (Path(fc) if fc else None)
        self._mix = _read_wav(self.mix_path)
        self._fc = _read_wav(self._fc_path) if self._fc_path else None
        self._tracks, self._workdir = None, None

    @classmethod
    def decode(cls, video: Path, stream: int, centre: int | None, workdir: Path, log=sys.stderr) -> "FilmAudio":
        """From the kept audio of the film when there is one (audiocache.py). workdir: for what cannot be kept."""
        from . import audiocache
        tracks = audiocache.open_tracks(video, [stream], workdir, log)
        try:
            self = cls(tracks[stream].mix_path)
        except BaseException:
            tracks.close()
            raise
        self._tracks, self._workdir = tracks, Path(workdir)
        if centre is not None:
            self._fc = tracks[stream].data[:, int(centre)]
        return self

    @property
    def fc_path(self) -> Path | None:
        """A WAV of the dialogue channel (what a transcriber wants), written when it is first asked for."""
        if self._fc_path is None and self._fc is not None:
            self._workdir.mkdir(parents=True, exist_ok=True)
            path = self._workdir / f"fc-{id(self):x}.wav"
            with wave.open(str(path), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(SR)
                for i in range(0, len(self._fc), SR * 600):
                    w.writeframes(self._fc[i:i + SR * 600].tobytes())
            self._fc_path = path
        return self._fc_path

    def close(self) -> None:
        """Release the memory maps (Windows cannot delete a mapped file). window() always copies, so
        nothing still points into them."""
        maps = [self._mix] + ([self._fc] if self._tracks is None else [])
        self._mix = np.zeros(0, dtype=np.int16)
        self._fc = None
        for m in maps:
            mm = getattr(m, "_mmap", None)
            if mm is not None:
                mm.close()
        if self._tracks is not None:
            self._tracks.close()

    @property
    def has_centre(self) -> bool:
        return self._fc is not None

    @property
    def duration(self) -> float:
        return len(self._mix) / SR

    def window(self, a: float, b: float, channel: str = "mix") -> np.ndarray:
        src = self._fc if (channel == "fc" and self._fc is not None) else self._mix
        i0, i1 = max(0, int(round(a * SR))), min(len(src), int(round(b * SR)))
        if i1 <= i0:
            return np.zeros(0, dtype=np.float32)
        return np.asarray(src[i0:i1], dtype=np.float32) / 32768.0


# ------------------------------------------------------------------ targets
@dataclass
class Target:
    id: int
    entry: str                 # wordlist entry matched ("fuck*", "oh my god")
    tier: str
    label: str                 # the words as written / heard
    origin: str                # "subtitles", "whisper", "centre"
    expect: tuple[float, float]  # where it should be, film time
    n_words: int = 1           # words in the listed phrase
    cue: dict | None = None    # subtitle cue {"start","end","text"} (file clock) and "shift"
    cue_word: int | None = None  # index of the first listed word among the cue's words
    heard: tuple[float, float] | None = None   # long-pass Whisper interval for this word, if any
    heard_conf: float | None = None
    # results
    evidence: dict = field(default_factory=dict)
    start: float | None = None
    end: float | None = None
    timing: str = ""
    reason: str = ""
    word: tuple[float, float] | None = None    # best estimate of the word itself (before padding)


def related(a: str, b: str) -> bool:
    """Same listed word in a different form ('fuckin' / 'fucking', 'Motherfucker' / 'fucker')."""
    na, nb = normalize(a.replace(" ", "")), normalize(b.replace(" ", ""))
    if not na or not nb:
        return False
    if na == nb or na in nb or nb in na:
        return True
    k = min(len(na), len(nb), 4)
    return k >= 4 and na[:k] == nb[:k]


_TAGS = re.compile(r"<[^>]+>|\{[^}]*\}")


def _cue_words(text: str) -> list[str]:
    return [t for t in text.split() if normalize(t)]


def subtitle_targets(cues: list[tuple[float, float, str]], wl: WordList, offsets=None) -> list[Target]:
    """One Target per listed word/phrase occurrence in the subtitles."""
    out: list[Target] = []
    for a, b, body in cues:
        toks = _cue_words(body)
        norm = [normalize(t) for t in toks]
        shift = offsets(a) if offsets is not None else 0.0
        i = 0
        while i < len(norm):
            m = wl.match_at(norm, i)
            if not m:
                i += 1
                continue
            n, e = m
            out.append(Target(len(out), e.text, e.tier, " ".join(toks[i:i + n]), "subtitles",
                              (a + shift, b + shift), n, {"start": a, "end": b, "text": body, "shift": shift}, i))
            i += n
    return out


def whisper_targets(hits: list[dict], start_id: int = 0) -> list[Target]:
    """Targets for listed words heard in a long Whisper pass (hits from profanity.match_words with
    zero padding; source in h['source'])."""
    out = []
    for h in hits:
        a, b = float(h.get("word_start", h["start"])), float(h.get("word_end", h["end"]))
        out.append(Target(start_id + len(out), h.get("matched") or "", h.get("tier") or "", h.get("label") or "",
                          h.get("source") or "whisper", (a, b), max(1, len(str(h.get("label") or "").split())),
                          heard=(a, b), heard_conf=h.get("confidence")))
    return out


def attach_heard(targets: list[Target], hits: list[dict], tol: float = 1.5) -> list[dict]:
    """Pair long-pass Whisper hits with subtitle targets of the same word near the cue; return the
    hits left over (words the subtitles do not have)."""
    used = set()
    for t in targets:
        lo, hi = t.expect[0] - tol, t.expect[1] + tol
        best, bd = None, None
        for k, h in enumerate(hits):
            if k in used:
                continue
            a, b = float(h.get("word_start", h["start"])), float(h.get("word_end", h["end"]))
            if b < lo or a > hi:
                continue
            if not (h.get("matched") == t.entry or related(str(h.get("label")), t.label)):
                continue
            d = abs((a + b) / 2 - (t.expect[0] + t.expect[1]) / 2)
            if bd is None or d < bd:
                best, bd = k, d
        if best is not None:
            used.add(best)
            h = hits[best]
            t.heard = (float(h.get("word_start", h["start"])), float(h.get("word_end", h["end"])))
            t.heard_conf = h.get("confidence")
    return [h for k, h in enumerate(hits) if k not in used]


# ------------------------------------------------------------------ timings of an earlier analysis
SAME_PLACE = 0.02   # s: an expected place this close to the saved one is the same (saved times are rounded)


def target_row(t: Target, reason: str | None = None) -> dict:
    """A target as the results and the saved analysis hold it."""
    return {"id": t.id, "label": t.label, "matched": t.entry, "origin": t.origin,
            "expect": [round(t.expect[0], 3), round(t.expect[1], 3)], "timing": t.timing,
            "word": list(t.word) if t.word else None, "mute": [t.start, t.end], "reason": reason or t.reason,
            "evidence": t.evidence, **({"cue_word": t.cue_word, "line": t.cue["text"]} if t.cue is not None else {})}


def restore(targets: list[Target], saved: list[dict]) -> list[Target]:
    """Give each target the timing the saved analysis found for it; returns those that have none.

    The same target: the same words and list entry at the same place, heard at the same place, and in a
    subtitle line the same word of the same line. A line may hold a word twice, with one expected place
    (the line's) for both, so each saved row is used once and in order (rows from before `cue_word`)."""
    def close(a, b):
        return abs(float(a[0]) - float(b[0])) <= SAME_PLACE and abs(float(a[1]) - float(b[1])) <= SAME_PLACE
    by: dict[tuple, list[dict]] = {}
    for o in saved:
        if o.get("timing") and "reason" in o and (o.get("mute") or [None])[0] is not None and o.get("expect"):
            by.setdefault((o.get("label"), o.get("matched")), []).append(o)
    todo = []
    for t in targets:
        rows = by.get((t.label, t.entry), [])
        best = None
        for o in rows:
            heard = (o.get("evidence") or {}).get("whisper_long")
            if not close(t.expect, o["expect"]) or (t.heard is None) != (heard is None) or (heard and not close(t.heard, heard)):
                continue
            if "cue_word" in o and (t.cue is None or o["cue_word"] != t.cue_word or o.get("line") != t.cue["text"]):
                continue
            d = abs(t.expect[0] - float(o["expect"][0]))
            if best is None or d < best[0]:
                best = (d, o)
        if best is None:
            todo.append(t)
            continue
        o = best[1]
        rows.remove(o)
        t.timing, t.reason, t.evidence = o["timing"], o["reason"], o.get("evidence") or {}
        t.word = tuple(o["word"]) if o.get("word") else None
        t.start, t.end = o["mute"]
    return todo


# ------------------------------------------------------------------ grouping
@dataclass
class Group:
    targets: list[Target]
    a: float
    b: float


def group_targets(targets: list[Target], gap: float = GROUP_GAP, max_len: float = MAX_GROUP) -> list[Group]:
    ts = sorted(targets, key=lambda t: t.expect[0])
    groups: list[Group] = []
    for t in ts:
        a, b = t.expect
        if t.heard:
            a, b = min(a, t.heard[0]), max(b, t.heard[1])
        if groups and a - groups[-1].b <= gap and max(b, groups[-1].b) - groups[-1].a <= max_len:
            g = groups[-1]
            g.targets.append(t)
            g.b = max(g.b, b)
        else:
            groups.append(Group([t], a, b))
    return groups


# ------------------------------------------------------------------ whisper on windows
def whisper_windows(audio: FilmAudio, windows: list[tuple[float, float, str]], *, backend: str, model: str,
                    language: str = "en", device: str = "auto", log=sys.stderr) -> list[list]:
    """Transcribe each (start, end, channel) window; returns per window a list of profanity.Word
    with film times. whisper.cpp: one whisper-cli run over all windows (the model loads once)."""
    from .profanity import Word
    out: list[list] = [[] for _ in windows]
    if not windows:
        return out
    if backend == "whispercpp":
        from . import devices, whispercpp
        exe = whispercpp.binary()
        if not exe:
            raise RuntimeError("whisper-cli not found")
        binfo = whispercpp.binary_info(exe)
        mpath = whispercpp.ensure_model(model, log)
        want_gpu = binfo["cuda_build"] and (device or "auto") != "cpu" and devices.cuda_available()
        with tempfile.TemporaryDirectory(prefix="cleanfilter-close-") as td:
            paths = []
            for k, (a, b, ch) in enumerate(windows):
                p = Path(td) / f"w{k:05d}.wav"
                x = np.clip(audio.window(a, b, ch) * 32768.0, -32768, 32767).astype(np.int16)
                with wave.open(str(p), "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(SR)
                    w.writeframes(x.tobytes())
                paths.append(p)
            batch = 60  # command-line length on Windows

            def run(files, gpu):
                cmd = [exe, "-m", str(mpath), "-l", language or "en", "-ojf", "-np", "-ml", "1", "-sow",
                       "-bs", "5"]
                if not gpu:
                    cmd.append("-ng")
                for f in files:
                    cmd += ["-f", str(f)]
                return subprocess.run(cmd, capture_output=True, text=True, errors="replace")
            for i in range(0, len(paths), batch):
                files = paths[i:i + batch]
                r = run(files, want_gpu)
                # a CUDA error on a shared GPU kills the whole batch: redo the windows without output,
                # once more on the GPU, then on the CPU
                for gpu in ([True, False] if want_gpu else [False]):
                    if r.returncode == 0:
                        break
                    tail = [ln for ln in r.stderr.splitlines() if "error" in ln.lower()][-3:]
                    todo = [f for f in files if not Path(str(f) + ".json").exists()]
                    print(f"[closepass] whisper-cli failed ({'; '.join(tail) or r.returncode}); retrying "
                          f"{len(todo)} windows on the {'GPU' if gpu else 'CPU'}", file=log, flush=True)
                    files = todo
                    r = run(files, gpu)
                if r.returncode != 0:
                    raise RuntimeError(f"whisper-cli failed on close-pass windows: {r.stderr[-800:]}")
            for k, p in enumerate(paths):
                jp = Path(str(p) + ".json")
                if not jp.exists():
                    continue
                doc = json.loads(jp.read_text(encoding="utf-8"))
                tuples, _tr, _m = whispercpp.words_from_json(doc, vad=True)
                a0 = windows[k][0]
                out[k] = [Word(a0 + s, a0 + e, n, raw, p_) for s, e, n, raw, p_ in tuples]
        return out
    # faster-whisper: keep the model loaded, transcribe each window array
    from faster_whisper import WhisperModel
    from .devices import pick
    dev = pick(device, "whisper")
    ct = "int8_float16" if dev == "cuda" else "int8"
    m = WhisperModel(model, device=dev, compute_type=ct)
    for k, (a, b, ch) in enumerate(windows):
        segs, _info = m.transcribe(audio.window(a, b, ch), language=language, beam_size=5, word_timestamps=True,
                                   vad_filter=False, condition_on_previous_text=False)
        ws = []
        for s in segs:
            for w in s.words or []:
                n = normalize(w.word)
                if n:
                    ws.append(Word(a + w.start, a + w.end, n, w.word.strip(), float(w.probability)))
        out[k] = ws
    return out


# ------------------------------------------------------------------ evidence
def _listed_in(words: list, wl: WordList) -> list[dict]:
    from .profanity import match_words
    return match_words(words, wl, 0.0, 0.0)


def _ctc(audio: FilmAudio, a: float, b: float, words: list[str], channel: str, log) -> list[align.AlignedWord]:
    x = audio.window(a, b, channel)
    if len(x) < SR // 4 or not words:
        return []
    em = align.emissions(x, log=log)
    res = align.align(em, words)
    for w in res:
        w.start += a
        w.end += a
    return res


@dataclass
class Alignment:
    """Where one channel's alignment put a target, and the confidently aligned words around it."""
    channel: str
    start: float
    end: float
    score: float                     # the listed word's own score (often low: the model learnt on audiobooks)
    prev: tuple[float, float] | None  # (end, score) of the nearest confident word before
    next: tuple[float, float] | None  # (start, score) of the nearest confident word after

    def bracket(self) -> tuple[float, float] | None:
        if self.prev and self.next:
            return self.prev[0], self.next[0]
        return None

    def as_list(self) -> list:
        return [round(self.start, 3), round(self.end, 3), round(self.score, 3),
                [round(self.prev[0], 3), round(self.prev[1], 2)] if self.prev else None,
                [round(self.next[0], 3), round(self.next[1], 2)] if self.next else None]


def _alignment(res: list[align.AlignedWord], i: int, n: int, channel: str) -> Alignment | None:
    ws = [w for w in res if i <= w.index < i + n]
    if len(ws) < n:
        return None
    a, b, sc = min(w.start for w in ws), max(w.end for w in ws), min(w.score for w in ws)
    prev = nxt = None
    for w in res:
        if w.index < i and w.score >= ANCHOR and (prev is None or w.end > prev[0]):
            prev = (w.end, w.score)
        if w.index >= i + n and w.score >= ANCHOR and (nxt is None or w.start < nxt[0]):
            nxt = (w.start, w.score)
    # an anchor far away does not bound the word usefully
    if prev and a - prev[0] > MAX_ANCHOR_GAP:
        prev = None
    if nxt and nxt[0] - b > MAX_ANCHOR_GAP:
        nxt = None
    return Alignment(channel, a, b, sc, prev, nxt)


def locate(targets: list[Target], audio: FilmAudio, wl: WordList, *, backend: str | None, model: str | None,
           language: str = "en", device: str = "auto", long_words: list | None = None, cues=None,
           offsets=None, prior_words: list | None = None, log=sys.stderr) -> dict:
    """Run the close pass over `targets` (modified in place). Returns run information.

    long_words: words of a long Whisper pass (the aligner text for targets the subtitles do not have).
    prior_words: words already transcribed around the targets on the centre channel (guided mode's
    first pass); when given, window A is not transcribed again.
    backend/model None: no Whisper windows (aligner and fallback only)."""
    t0 = time.time()
    groups = group_targets(targets)
    info: dict = {"targets": len(targets), "groups": len(groups)}
    # ---- Whisper windows: A (centre channel, wide), B (full mix, narrower)
    win_a, win_b = [], []
    for g in groups:
        win_a.append((max(0.0, g.a - WIN_MARGIN_A), min(audio.duration, g.b + WIN_MARGIN_A), "fc"))
        win_b.append((max(0.0, g.a - WIN_MARGIN_B[0]), min(audio.duration, g.b + WIN_MARGIN_B[1]), "mix"))
    heard_a: list[list] = [[] for _ in groups]
    heard_b: list[list] = [[] for _ in groups]
    if prior_words is not None:
        heard_a = [[w for w in prior_words if wa <= w.start <= wb] for wa, wb, _c in win_a]
    if backend and model:
        t1 = time.time()
        todo = (win_b if prior_words is not None else win_a + win_b)
        res = whisper_windows(audio, todo, backend=backend, model=model, language=language, device=device, log=log)
        if prior_words is not None:
            heard_b = res
        else:
            heard_a, heard_b = res[:len(groups)], res[len(groups):]
        info["whisper_windows"] = len(todo)
        info["whisper_s"] = round(time.time() - t1, 1)
        print(f"[closepass] Whisper on {len(todo)} windows in {info['whisper_s']}s", file=log, flush=True)
    t2 = time.time()
    for gi, g in enumerate(groups):
        ca, cb = max(0.0, g.a - CTC_MARGIN), min(audio.duration, g.b + CTC_MARGIN)
        hits_a = _listed_in(heard_a[gi], wl)
        hits_b = _listed_in(heard_b[gi], wl)
        # aligner text: the subtitle cues overlapping the window (the window grows to hold them
        # whole: text cut off at the window's end would be crammed into its last frames)
        sub_ts = [t for t in g.targets if t.cue is not None]
        text_words: list[str] = []
        base: dict[int, int] = {}
        if cues is not None and sub_ts:
            shift = sub_ts[0].cue["shift"]
            seen = [(a, b, body) for (a, b, body) in cues if b + shift > ca + 0.3 and a + shift < cb - 0.3]
            for (a, b, body) in seen:
                for t in sub_ts:
                    if t.cue["start"] == a and t.cue["end"] == b and t.cue["text"] == body:
                        base[t.id] = len(text_words) + (t.cue_word or 0)
                text_words += _cue_words(body)
            if seen:
                ca = max(0.0, min(ca, seen[0][0] + shift - 0.5))
                cb = min(audio.duration, max(cb, seen[-1][1] + shift + 0.5))
        ctc = {}
        if text_words:
            ctc["mix"] = _ctc(audio, ca, cb, text_words, "mix", log)
            if audio.has_centre:
                ctc["fc"] = _ctc(audio, ca, cb, text_words, "fc", log)
        alt_src = heard_a[gi] or heard_b[gi] or [w for w in (long_words or []) if ca <= w.start <= cb]
        alt_words = [w for w in alt_src if ca - 0.5 <= w.start <= cb + 0.5]
        alt_ctc = None
        for t in g.targets:
            ev: dict = {}
            als: list[Alignment] = []
            if t.id in base:
                for ch, res in ctc.items():
                    al = _alignment(res, base[t.id], t.n_words, ch)
                    if al:
                        als.append(al)
            elif alt_words:
                # no subtitle text: align what Whisper heard in the window and find this word in it
                if alt_ctc is None:
                    txt = [w.raw for w in alt_words]
                    alt_ctc = {"mix": _ctc(audio, ca, cb, txt, "mix", log)}
                    if audio.has_centre:
                        alt_ctc["fc"] = _ctc(audio, ca, cb, txt, "fc", log)
                ref = t.heard or t.expect
                first = (t.label.split() or [t.entry])[0]
                cands = [k for k, w in enumerate(alt_words) if related(w.text, first)]
                if cands:
                    k = min(cands, key=lambda k: abs(alt_words[k].start - ref[0]))
                    for ch, res in alt_ctc.items():
                        al = _alignment(res, k, t.n_words, ch)
                        if al:
                            als.append(al)
            for al in als:
                ev["ctc_" + ("centre" if al.channel == "fc" else "mix")] = al.as_list()
            # Whisper window support for this target
            region = (t.expect[0] - 1.5, t.expect[1] + 1.5)
            if t.heard:
                region = (min(region[0], t.heard[0] - 1.0), max(region[1], t.heard[1] + 1.0))
            wins = []
            for name, hits in (("whisper_centre", hits_a), ("whisper_mix", hits_b)):
                ok = [h for h in hits if h["end"] >= region[0] and h["start"] <= region[1]
                      and (h.get("matched") == t.entry or related(str(h.get("label")), t.label))]
                if ok:
                    ev[name] = [[round(h["start"], 3), round(h["end"], 3), h.get("label")] for h in ok]
                    wins += [(h["start"], h["end"]) for h in ok]
            if t.heard:
                ev["whisper_long"] = [round(t.heard[0], 3), round(t.heard[1], 3)]
            t.evidence = ev
            _decide(t, als, wins, audio)
            if t.timing == "line":
                st = _steady(t, audio, log)
                if st:
                    ev["steady"] = [round(st[0], 3), round(st[1], 3), st[2], round(st[3], 3)]
                    _make_steady(t, st)
    info["align_s"] = round(time.time() - t2, 1)
    info["elapsed_s"] = round(time.time() - t0, 1)
    return info


def _steady(t: Target, audio: FilmAudio, log) -> tuple[float, float, int, float] | None:
    """Align the target's own cue with three differently cut windows on each channel; when the runs
    agree on the word's place, return (start, end, runs agreeing, best score)."""
    if t.cue is None or t.cue_word is None:
        return None
    words = _cue_words(t.cue["text"])
    a, b = t.expect
    runs: list[Alignment] = []
    for ma, mb in STEADY_RUNS:
        for ch in (("fc", "mix") if audio.has_centre else ("mix",)):
            res = _ctc(audio, max(0.0, a - ma), min(audio.duration, b + mb), words, ch, log)
            al = _alignment(res, t.cue_word, t.n_words, ch)
            if al:
                runs.append(al)
    best: list[Alignment] = []
    for x in runs:
        c = [y for y in runs if abs(y.start - x.start) <= STEADY_AGREE and abs(y.end - x.end) <= STEADY_AGREE]
        if len(c) > len(best):
            best = c
    need = STEADY_MIN if audio.has_centre else STEADY_MIN // 2
    score = max((y.score for y in best), default=0.0)
    if len(best) < need or score < STEADY_SCORE:
        return None
    return min(y.start for y in best), max(y.end for y in best), len(best), score


def _make_steady(t: Target, st: tuple[float, float, int, float]) -> None:
    a, b, n, score = st
    t.word = (round(a, 3), round(b, 3))
    t.start, t.end = round(max(0.0, a - STEADY_PAD), 3), round(b + STEADY_PAD, 3)
    t.timing = "steady"
    t.reason = (f"word placed by the aligner in the same spot whichever way its line was cut "
                f"({n} of {len(STEADY_RUNS) * 2} runs agree)")


def _refine(audio: FilmAudio, a: float, b: float, lo: float, hi: float) -> tuple[float, float]:
    """Widen [a, b] to where the word's sound dies away (centre channel when there is one), never
    past [lo, hi]."""
    env_a, env_b = max(lo, a - 0.6), min(hi, b + 0.8)
    if env_b - env_a < 0.05:
        return a, b
    x = audio.window(env_a, env_b, "fc" if audio.has_centre else "mix")
    env = align.envelope(x)
    ra, rb = align.refine_edges(env, a - env_a, b - env_a, lo - env_a, hi - env_a)
    return env_a + ra, env_a + rb


def _decide(t: Target, als: list[Alignment], wins: list[tuple[float, float]], audio: FilmAudio) -> None:
    """Pin the word, or bound it between confidently aligned neighbours, or fall back to the line.
    Sets t.start/end/timing/reason/word."""
    supported = [al for al in als if any(wa - AGREE_TOL <= al.end and al.start <= wb + AGREE_TOL for wa, wb in wins)]
    # 1. the aligner placed the word itself confidently, and a Whisper window heard it there
    good = sorted([al for al in supported if al.score >= CTC_OK], key=lambda al: -al.score)
    if good:
        al = good[0]
        lo = al.prev[0] if al.prev else al.start - 1.0
        hi = al.next[0] if al.next else al.end + 1.0
        wa, wb = _refine(audio, al.start, al.end, lo, hi)
        t.word = (round(wa, 3), round(wb, 3))
        t.start, t.end = round(max(0.0, wa - PAD_BEFORE), 3), round(wb + PAD_AFTER, 3)
        t.timing = "pinned"
        t.reason = f"word timed by the close pass (aligner score {al.score:.2f}, heard by Whisper in a close window)"
        return
    # 2. the word lies between two confidently aligned neighbouring words (all channels that
    #    bracket it agree): mute everything between them
    brs = [(al, al.bracket()) for al in als if al.bracket()]
    brs = [(al, br) for al, br in brs if br[1] - br[0] <= MAX_BRACKET and br[1] > br[0]]
    if brs and (supported or len(brs) >= 2 or not wins):
        lo = min(br[0] for _al, br in brs)
        hi = max(br[1] for _al, br in brs)
        al = brs[0][0]
        lo, hi = min(lo, al.start), max(hi, al.end)
        t.word = (round(lo, 3), round(hi, 3))
        t.start, t.end = round(max(0.0, lo - BRACKET_PAD), 3), round(hi + BRACKET_PAD, 3)
        t.timing = "bracketed"
        t.reason = "word bounded by the words around it (close pass); muting the gap between them"
        return
    # 3. fail safe: everywhere the word could be
    lo = hi = None

    def add(a, b):
        nonlocal lo, hi
        lo = a if lo is None else min(lo, a)
        hi = b if hi is None else max(hi, b)
    if t.cue is not None:
        add(t.expect[0] - LINE_MARGIN, t.expect[1] + LINE_MARGIN)
    for al in als:
        add(al.start - 0.3, al.end + 0.3)
    for a, b in wins:
        add(a - 0.3, b + 0.3)
    if t.heard:
        add(t.heard[0] - 0.5, t.heard[1] + 0.5)
    if lo is None:
        add(t.expect[0] - LINE_MARGIN, t.expect[1] + LINE_MARGIN)
    # a confident word on both channels before / after the target is not part of it: trim the line
    # to the nearest such anchors (only when every channel agrees on them)
    if len(als) >= 1 and t.cue is not None:
        prevs = [al.prev for al in als]
        nexts = [al.next for al in als]
        if all(p and p[1] >= 0.9 for p in prevs):
            lo = max(lo, min(p[0] for p in prevs) - BRACKET_PAD)
        if all(n and n[1] >= 0.9 for n in nexts):
            hi = min(hi, max(n[0] for n in nexts) + BRACKET_PAD)
        for a, b in wins:  # never trim away where Whisper heard it
            lo, hi = min(lo, a - 0.3), max(hi, b + 0.3)
    t.start, t.end = round(max(0.0, lo), 3), round(hi, 3)
    t.word = None
    if t.cue is not None:
        t.timing = "line"
        t.reason = "could not pin down the word; muting the line"
    elif wins or als:
        t.timing = "approximate"
        t.reason = "heard by Whisper but not pinned down by the close pass; muting around it"
    else:
        t.timing = "unconfirmed"
        t.reason = "heard once by the long Whisper pass, not again in the close pass; muting around it"


DUP_REACH = 3.0  # a word only Whisper heard, this close to the same word in the subtitles, is that word


def drop_duplicates(targets: list[Target]) -> tuple[list[Target], list[Target]]:
    """A word heard only by the long Whisper pass that the close pass could not confirm, near the same
    word in the subtitles that the close pass did locate, is that subtitle word mistimed by the long
    pass (D&W: "Motherfucker!" 2.5 s early) and not a second utterance: drop it, or its wide
    approximate mute joins the line around it. Confirmed ones (pinned/bracketed) are always kept."""
    located = [t for t in targets if t.cue is not None and t.word is not None]
    keep, drop = [], []
    for t in targets:
        if t.cue is None and t.timing in ("approximate", "unconfirmed"):
            ref = t.heard or t.expect
            twin = [u for u in located if related(u.label, t.label)
                    and u.word[0] - DUP_REACH <= ref[1] and ref[0] <= u.word[1] + DUP_REACH]
            if twin:
                t.reason = f"same word as the subtitle word at {twin[0].word[0]:.2f} s (mistimed by the long pass)"
                drop.append(t)
                continue
        keep.append(t)
    return keep, drop


# ------------------------------------------------------------------ whole lines (crude-line filter)
LINE_OK = 0.45          # mean word score for a line's alignment to be trusted
LINE_EDGE_OK = 0.30     # a first / last word aligned worse than this does not set the edge alone
LINE_AGREE = 0.35       # the channels agree on an edge when they are this close (s)
LINE_PAD = 0.20         # padding around an aligned line (s)
PHRASE_OK = 0.60        # mean word score for a phrase inside a line to be muted on its own
PHRASE_PAD = 0.20       # padding around it (s), but not over a confidently aligned neighbouring word
PHRASE_KEEP = 0.05      # s of padding a neighbouring word can never take away
LINE_WINDOWS = (1.5, 5.0)  # aligner window margins to try: the second when the first is not confident


def line_key(i: int, cues: list[tuple[float, float, str]], shift: float, phrase: tuple[int, int] | None) -> str:
    """Everything locate_lines looks at for a line besides the audio: the line, its neighbours, the clock."""
    near = [[round(float(c[0]), 3), round(float(c[1]), 3), c[2]] for c in cues[max(0, i - 6):i + 7]]
    return hashlib.sha256(json.dumps([near, i - max(0, i - 6), round(shift, 2), list(phrase) if phrase else None])
                          .encode("utf-8")).hexdigest()[:20]


@dataclass
class LineSpan:
    start: float
    end: float
    timing: str              # "aligned", "wide" (channels or edges disagree: union) or "line" (cue span)
    score: float
    words: int = 0
    phrase: tuple[float, float] | None = None   # the asked-for words of the line, padded, when they are certain


def _phrase_between(runs: list[list], i: int, j: int, base: int, n_words: int, audio: FilmAudio
                    ) -> tuple[float, float] | None:
    """The aligner learnt on audiobooks and is often unsure of a crude word while certain of the words next to
    it: then everything between those neighbours is the phrase. At an end of the line there is no neighbour,
    and the phrase runs to where the sound of the line's last (first) word dies away."""
    spans = []
    for res in runs:
        by = {w.index: w for w in res}
        line = [w for w in res if base <= w.index < base + n_words]
        if i not in by or j - 1 not in by or float(np.mean([w.score for w in line])) < LINE_OK:
            continue
        prev, nxt = by.get(i - 1) if i > base else None, by.get(j) if j < base + n_words else None
        if (i > base and (prev is None or prev.score < ANCHOR)) or (j < base + n_words and (nxt is None or nxt.score < ANCHOR)):
            continue
        if prev is None and nxt is None:
            continue
        a, b = by[i].start, by[j - 1].end
        ra, rb = _refine(audio, a, b, a - 0.3 if prev is None else prev.end, b + 0.5 if nxt is None else nxt.start)
        # an unsure first or last word gets the padding of a whole-line mute on its open side
        spans.append((prev.end if prev is not None else ra - LINE_PAD, nxt.start if nxt is not None else rb + LINE_PAD))
    if not spans or max(x[0] for x in spans) - min(x[0] for x in spans) > LINE_AGREE or \
            max(x[1] for x in spans) - min(x[1] for x in spans) > LINE_AGREE:
        return None
    a, b = min(x[0] for x in spans) - PHRASE_KEEP, max(x[1] for x in spans) + PHRASE_KEEP
    return round(max(0.0, a), 3), round(min(audio.duration, b), 3)


def _phrase_in(runs: list[list], base: int, at: tuple[int, int], n_words: int, audio: FilmAudio
               ) -> tuple[float, float] | None:
    """Where words at[0]..at[1]-1 of a line are, from each channel's alignment of it (`runs`, the line's first
    word has index `base`). A channel is sure when the phrase scores well and its first and last words were
    really heard; the sure channels must agree on both ends. With none, the words around it can still bound
    it (_phrase_between)."""
    i, j = base + at[0], base + at[1]
    sure = []
    for res in runs:
        ws = [w for w in res if i <= w.index < j]
        if not ws or ws[0].index != i or ws[-1].index != j - 1:
            continue
        sc = float(np.mean([w.score for w in ws]))
        if sc >= PHRASE_OK and ws[0].score >= LINE_EDGE_OK and ws[-1].score >= LINE_EDGE_OK:
            before = max((w.end for w in res if w.index < i and w.score >= ANCHOR), default=None)
            after = min((w.start for w in res if w.index >= j and w.score >= ANCHOR), default=None)
            sure.append((ws[0].start, ws[-1].end, before, after))
    if not sure:
        return _phrase_between(runs, i, j, base, n_words, audio)
    if max(s[0] for s in sure) - min(s[0] for s in sure) > LINE_AGREE or \
            max(s[1] for s in sure) - min(s[1] for s in sure) > LINE_AGREE:
        return None
    a, b = min(s[0] for s in sure), max(s[1] for s in sure)
    lo = max([s[2] for s in sure if s[2] is not None and s[2] <= a], default=a - 0.3)
    hi = min([s[3] for s in sure if s[3] is not None and s[3] >= b], default=b + 0.5)
    ra, rb = _refine(audio, a, b, max(lo, a - 0.3), min(hi, b + 0.5))
    return (round(max(0.0, min(a - PHRASE_KEEP, max(ra - PHRASE_PAD, lo))), 3),
            round(min(audio.duration, max(b + PHRASE_KEEP, min(rb + PHRASE_PAD, hi))), 3))


def locate_lines(indices: list[int], cues: list[tuple[float, float, str]], audio: FilmAudio, offsets=None,
                 log=sys.stderr, phrases: dict[int, tuple[int, int]] | None = None) -> dict[int, LineSpan]:
    """Where whole subtitle lines are spoken: the cue and its neighbours are aligned with the audio on
    each channel, and the line runs from its first to its last word. Never trusts the cue's own time
    when the aligner is sure; when it is not, mutes everywhere the line could be.
    phrases: {line: (first, last + 1)} words of a line to place on their own as well (LineSpan.phrase)."""
    out: dict[int, LineSpan] = {}
    for i in indices:
        a, b, body = cues[i]
        words = _cue_words(_TAGS.sub("", body))
        shift = offsets(a) if offsets is not None else 0.0
        ea, eb = a + shift, b + shift
        found: list[tuple[float, float, float, float, float]] = []   # start, end, mean, first, last score
        runs: list[list] = []
        base = 0
        for margin in LINE_WINDOWS:
            found, runs = [], []
            ca, cb = max(0.0, ea - margin), min(audio.duration, eb + margin)
            text: list[str] = []
            base = 0
            j0 = i
            while j0 > 0 and cues[j0 - 1][1] + shift > ca + 0.3 and i - j0 < 6:
                j0 -= 1
            j1 = i
            while j1 + 1 < len(cues) and cues[j1 + 1][0] + shift < cb - 0.3 and j1 - i < 6:
                j1 += 1
            for j in range(j0, j1 + 1):
                if j == i:
                    base = len(text)
                    text += words
                else:
                    text += _cue_words(_TAGS.sub("", cues[j][2]))
            ca = max(0.0, min(ca, cues[j0][0] + shift - 0.5))
            cb = min(audio.duration, max(cb, cues[j1][1] + shift + 0.5))
            for ch in (("fc", "mix") if audio.has_centre else ("mix",)):
                whole = _ctc(audio, ca, cb, text, ch, log)
                res = [w for w in whole if base <= w.index < base + len(words)]
                if res:
                    runs.append(whole)
                    found.append((min(w.start for w in res), max(w.end for w in res),
                                  float(np.mean([w.score for w in res])), res[0].score, res[-1].score))
            if found and max(f[2] for f in found) >= LINE_OK:
                break
        best = max(found, key=lambda f: f[2]) if found else None
        if best is None or best[2] < LINE_OK:
            lo, hi = ea - LINE_MARGIN, eb + LINE_MARGIN
            for f in found:     # keep the unsure places too, unless they are far off (forced onto other speech)
                if f[1] >= ea - 2.0 and f[0] <= eb + 2.0:
                    lo, hi = min(lo, f[0]), max(hi, f[1])
            out[i] = LineSpan(round(max(0.0, lo), 3), round(min(hi, audio.duration), 3), "line",
                              round(best[2], 3) if best else 0.0, len(words))
            continue
        lo, hi, timing = best[0], best[1], "aligned"
        good = [f for f in found if f[2] >= LINE_OK]
        if max(f[0] for f in good) - min(f[0] for f in good) > LINE_AGREE or \
                max(f[1] for f in good) - min(f[1] for f in good) > LINE_AGREE:
            lo, hi, timing = min(f[0] for f in good), max(f[1] for f in good), "wide"
        if best[3] < LINE_EDGE_OK and min(ea, lo) < lo:   # unsure first word: the cue may start earlier
            lo, timing = max(ea, lo - 1.0), "wide"
        if best[4] < LINE_EDGE_OK and max(eb, hi) > hi:
            hi, timing = min(eb, hi + 1.0), "wide"
        lo, hi = _refine(audio, lo, hi, lo - 0.3, hi + 0.5)
        out[i] = LineSpan(round(max(0.0, lo - LINE_PAD), 3), round(min(hi + LINE_PAD, audio.duration), 3), timing,
                          round(best[2], 3), len(words),
                          _phrase_in(runs, base, phrases[i], len(words), audio) if phrases and i in phrases else None)
    return out


def aligner_offsets(cues: list[tuple[float, float, str]], audio: FilmAudio, window: float = 300.0,
                    search: float = 8.0, per_block: int = 3, log=sys.stderr) -> dict[int, float]:
    """Subtitle clock offsets ({block: seconds}, like profanity.estimate_sub_offsets) without a Whisper
    pass: a few long lines per block are aligned in a wide window, and the median of the confident
    ones is the block's offset."""
    blocks: dict[int, list[tuple[float, float, str]]] = {}
    for c in cues:
        n = len(_cue_words(_TAGS.sub("", c[2])))
        if 6 <= n <= 20 and "\u266a" not in c[2]:
            blocks.setdefault(int(c[0] // window), []).append(c)
    out: dict[int, float] = {}
    for blk, cs in blocks.items():
        cs = sorted(cs, key=lambda c: -len(_cue_words(c[2])))[:per_block]
        got = []
        for a, b, body in cs:
            res = _ctc(audio, max(0.0, a - search), min(audio.duration, b + search), _cue_words(_TAGS.sub("", body)),
                       "fc", log)
            if res and float(np.mean([w.score for w in res])) >= 0.75:
                got.append(min(w.start for w in res) - a)
        if got:
            out[blk] = round(float(np.median(got)), 2)
    return out


# ------------------------------------------------------------------ output
def segments(targets: list[Target], dur: float | None = None) -> list[dict]:
    """Profanity segments (one per target, not merged) in the detector's format."""
    out = []
    for t in targets:
        if t.start is None:
            continue
        end = min(t.end, dur) if dur else t.end
        conf = {"pinned": 0.95, "bracketed": 0.9, "steady": 0.85}.get(t.timing, 0.6)
        if t.timing == "unconfirmed":
            conf = 0.4
        s = {"start": t.start, "end": round(end, 3), "action": "mute", "reason": "profanity",
             "label": t.label, "tier": t.tier, "matched": t.entry, "confidence": conf,
             "source": t.origin, "timing": t.timing, "timing_note": t.reason, "target": t.id}
        if t.word:
            s["word_start"], s["word_end"] = t.word
        if t.cue is not None:
            s["line_text"] = t.cue["text"]
            s["cue_span"] = [round(t.expect[0], 3), round(t.expect[1], 3)]
        if t.timing == "line":
            s["line_mute"] = True
        out.append(s)
    return out


def reconcile(targets: list[Target], segs: list[dict]) -> dict:
    """Per subtitle target: which final segment covers it and how it was timed; and the list of
    subtitle targets left without a mute (must be empty)."""
    rows, missing = [], []
    for t in targets:
        if t.cue is None:
            continue
        a, b = (t.word if t.word else (t.start, t.end)) if t.start is not None else (None, None)
        cover = None
        if a is not None:
            for s in segs:
                if s.get("action") in ("mute", "cut", "skip") and float(s["start"]) <= a + 1e-6 \
                        and float(s["end"]) >= b - 1e-6:
                    cover = s
                    break
        row = {"target": t.id, "label": t.label, "matched": t.entry, "cue": t.cue["text"] if t.cue else None,
               "cue_span": [round(t.expect[0], 3), round(t.expect[1], 3)], "timing": t.timing,
               "word": list(t.word) if t.word else None,
               "muted": [float(cover["start"]), float(cover["end"])] if cover else None}
        rows.append(row)
        if cover is None:
            missing.append(row)
    return {"subtitle_words": len(rows), "unmuted": missing,
            "pinned": sum(1 for r in rows if r["word"]), "line": sum(1 for r in rows if r["timing"] == "line"),
            "words": rows}


# ------------------------------------------------------------------ runs and merging
def _cue_of(s: dict) -> tuple[float, float] | None:
    c = s.get("cue_span")
    return (float(c[0]), float(c[1])) if c else None


def run_is_loose(parts: list[dict], a: float, b: float) -> bool:
    """Are a run's words all timed, with enough speech between them to be worth hearing? Then they are muted
    one by one and not as a run."""
    if not parts or any(p.get("line_mute") or p.get("timing") not in ("pinned", "bracketed", "steady") for p in parts):
        return False
    pos, muted = float(a), 0.0
    for p in sorted(parts, key=lambda p: float(p["start"])):
        s, e = max(pos, float(p["start"])), float(p["end"])
        if e > s:
            muted, pos = muted + e - s, e
    return (float(b) - float(a)) - muted >= RUN_LOOSE


def find_runs(segs: list[dict], cues=None, offsets=None, min_words: int = RUN_MIN_WORDS, gap: float = RUN_GAP,
              line_frac: float = RUN_LINE_FRAC) -> tuple[list[dict], dict]:
    """Dense swearing becomes one segment covering the whole line(s): the mute would leave only
    fragments of speech anyway, and the clean edition shows the line as (cleaned) forced subtitles.

    A run is (a) `min_words` or more listed words from the subtitles, each mute starting within `gap`
    seconds of the previous one's end, or (b) one subtitle line with two or more listed words whose
    mutes cover at least `line_frac` of the line's time. Overlapping runs join. The run covers its
    words and the (clock-corrected) spans of their lines. Returns (segments, info)."""
    segs = sorted(segs, key=lambda s: (s["start"], s["end"]))
    subs = [k for k, s in enumerate(segs) if _cue_of(s) and s.get("action", "mute") == "mute"]
    member: set[int] = set()
    # (a) chains of close listed words
    chain: list[int] = []
    for k in subs + [None]:
        if k is not None and chain and segs[k]["start"] - segs[chain[-1]]["end"] <= gap:
            chain.append(k)
            continue
        if len(chain) >= min_words:
            member.update(chain)
        chain = [k] if k is not None else []
    # (b) lines mostly muted
    by_cue: dict[tuple[float, float], list[int]] = {}
    for k in subs:
        by_cue.setdefault(_cue_of(segs[k]), []).append(k)
    for (ca, cb), ks in by_cue.items():
        if len(ks) < 2 or cb <= ca:
            continue
        iv = sorted((max(ca, segs[k]["start"]), min(cb, segs[k]["end"])) for k in ks)
        covered, cur_a, cur_b = 0.0, None, None
        for a, b in iv:
            if b <= a:
                continue
            if cur_b is None or a > cur_b:
                covered += (cur_b - cur_a) if cur_b is not None else 0.0
                cur_a, cur_b = a, b
            else:
                cur_b = max(cur_b, b)
        covered += (cur_b - cur_a) if cur_b is not None else 0.0
        if covered >= line_frac * (cb - ca):
            member.update(ks)
    if not member:
        return segs, {"runs": 0, "words": 0, "seconds": 0.0}
    # whole lines: every listed word of a line in a run belongs to the run
    lines = {_cue_of(segs[k]) for k in member}
    member.update(k for k in subs if _cue_of(segs[k]) in lines)
    # group members into runs: overlapping spans (word mutes plus their lines) join
    spans = []
    for k in sorted(member, key=lambda k: segs[k]["start"]):
        ca, cb = _cue_of(segs[k])
        a, b = min(segs[k]["start"], ca), max(segs[k]["end"], cb)
        if spans and a <= spans[-1][1] + 0.3:
            spans[-1][1] = max(spans[-1][1], b)
            spans[-1][2].append(k)
        else:
            spans.append([a, b, [k]])
    loose = [x for x in spans if run_is_loose([segs[k] for k in x[2]], x[0], x[1])]
    spans = [x for x in spans if x not in loose]
    member -= {k for x in loose for k in x[2]}
    out = [s for k, s in enumerate(segs) if k not in member]
    tier_rank = {"strong": 0, "moderate": 1, "blasphemy": 2, "mild": 3}
    for a, b, ks in spans:
        parts = [segs[k] for k in ks]
        texts = []
        for p in parts:
            if p.get("line_text") and p["line_text"] not in texts:
                texts.append(p["line_text"])
        line = " / ".join(" ".join(t.split()) for t in texts)
        tiers = sorted({p.get("tier") or "" for p in parts}, key=lambda t: tier_rank.get(t, 9))
        out.append({"start": round(a, 3), "end": round(b, 3), "action": "mute", "reason": "profanity",
                    "label": f"\u201c{line}\u201d", "tier": tiers[0] if tiers else None,
                    "matched": ", ".join(dict.fromkeys(str(p.get("matched")) for p in parts)),
                    "confidence": min(float(p.get("confidence", 0.6)) for p in parts),
                    "source": parts[0].get("source"), "timing": "run", "run": True,
                    "timing_note": f"{len(parts)} listed words close together; muting the whole line "
                                   "(the clean edition shows it as subtitles)",
                    "line_text": "\n".join(texts), "cue_span": [round(a, 3), round(b, 3)],
                    "parts": [{k: p.get(k) for k in ("start", "end", "label", "tier", "matched", "timing", "word_start",
                                                    "word_end", "source", "confidence", "line_mute", "timing_note")
                               if p.get(k) is not None} for p in parts]})
    out.sort(key=lambda s: (s["start"], s["end"]))
    return out, {"runs": len(spans), "words": len(member),
                 "seconds": round(sum(b - a for a, b, _k in spans), 1)}


def merge_segments(segs: list[dict], gap: float = 0.05) -> list[dict]:
    """Join overlapping mutes. The joined segment keeps its pieces in `parts` (each listed word with
    its own timing), so the review can show and split them."""
    order = sorted(segs, key=lambda s: (s["start"], s["end"]))
    out: list[dict] = []
    rank = {"run": 0, "line": 1, "unconfirmed": 2, "approximate": 3, "steady": 4, "bracketed": 5, "pinned": 6}
    for s in order:
        if out and s.get("action") == out[-1].get("action") and s["start"] <= out[-1]["end"] + gap:
            m = out[-1]
            if "_pieces" not in m:
                m["_pieces"] = [dict(m)]
            m["_pieces"].append(dict(s))
            m["end"] = max(m["end"], s["end"])
            continue
        out.append(dict(s))
    res = []
    for m in out:
        pieces = m.pop("_pieces", None)
        if not pieces:
            res.append(m)
            continue
        flat = []
        for p in pieces:
            flat += p.get("parts") or [{k: p.get(k) for k in ("start", "end", "label", "tier", "matched", "timing",
                                                              "word_start", "word_end", "source", "confidence",
                                                              "line_mute", "timing_note") if p.get(k) is not None}]
        labels = list(dict.fromkeys(str(p.get("label")) for p in pieces if p.get("label")))
        worst = min(pieces, key=lambda p: rank.get(p.get("timing", ""), 9))
        texts = list(dict.fromkeys(p["line_text"] for p in pieces if p.get("line_text")))
        m.update({"label": ", ".join(labels), "confidence": min(float(p.get("confidence", 0.6)) for p in pieces),
                  "timing": worst.get("timing"), "timing_note": worst.get("timing_note"), "parts": flat,
                  "matched": ", ".join(dict.fromkeys(str(p.get("matched")) for p in pieces))})
        if any(p.get("run") for p in pieces):
            m["run"] = True
        if any(p.get("line_mute") for p in pieces):
            m["line_mute"] = True
        if texts:
            m["line_text"] = "\n".join(texts)
        for k in ("word_start", "word_end", "target"):
            m.pop(k, None)
        res.append(m)
    return res
