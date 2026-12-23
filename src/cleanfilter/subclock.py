"""How far a subtitle file's clock is from the film's, measured against what Whisper heard.

A subtitle file made for another release can start late, or run at another frame rate: a file timed at
24 fps on a 23.976 fps film is 0.1% fast, 0.6 s at the start and 8 s at the end of a two-hour film. The
mutes are timed on the audio, so without this the clean subtitles drift away from the picture, and the
"muted lines" track shows the wrong lines.

Three-word sequences that open a subtitle line are looked up in the transcript. Each match votes for an
offset; the votes are followed through the film in blocks, and a straight line through the blocks is used
when it explains them (one release against another is a shift plus a speed). Otherwise the offset goes
from block to block (another cut of the film, with jumps).
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field

from .wordlist import normalize

REACH = 20.0        # s: the furthest a subtitle line may be from its speech
BLOCK = 120.0       # s of film per block
MIN_BLOCK = 4       # agreeing lines a block needs
MIN_TOTAL = 12      # agreeing lines the whole film needs
AGREE = 0.75        # s: votes this close belong together (hand-timed lines start a little early or late)
LINE_FIT = 0.4      # s: a block this close to the straight line is explained by it
LINE_SHARE = 0.8    # share of the blocks the line must explain
MIN_SHIFT = 0.15    # s: an offset never larger than this is not worth touching


@dataclass
class Clock:
    """offset(t): seconds to add to a subtitle time t."""
    points: list[tuple[float, float]] = field(default_factory=list)   # (subtitle time, offset), sorted
    line: tuple[float, float] | None = None                           # offset = a + b * t
    anchors: int = 0

    def __call__(self, t: float) -> float:
        if self.line is not None:
            return self.line[0] + self.line[1] * t
        p = self.points
        if not p:
            return 0.0
        if t <= p[0][0]:
            return p[0][1]
        if t >= p[-1][0]:
            return p[-1][1]
        j = bisect.bisect_right(p, (t, float("inf")))
        (t0, o0), (t1, o1) = p[j - 1], p[j]
        return o0 + (o1 - o0) * (t - t0) / (t1 - t0)

    def info(self, last: float) -> dict:
        return {"start_s": round(self(0.0), 2), "end_s": round(self(last), 2), "lines_matched": self.anchors,
                "shape": "steady" if self.line is not None else "by part"}


def _median(v: list[float]) -> float:
    v = sorted(v)
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def _spoken(text: str) -> list[str]:
    from .crude import clean_line      # no tags, [sounds] or speaker names: nobody says those
    return [w for w in (normalize(x) for x in clean_line(text).split()) if w]


def anchors(cues: list[tuple[float, float, str]], words: list[tuple[float, str]]) -> list[tuple[float, float]]:
    """(cue start, offset) of every place where a cue's first three words were heard within REACH."""
    heard: dict[tuple[str, str, str], list[float]] = {}
    for k in range(len(words) - 2):
        if words[k + 2][0] - words[k][0] <= 4.0:
            heard.setdefault((words[k][1], words[k + 1][1], words[k + 2][1]), []).append(words[k][0])
    toks = [(_spoken(body), a) for a, _b, body in cues]
    out = []
    for i, (ws, a) in enumerate(toks):
        # a short line goes on into the next one, when that follows at once
        if 0 < len(ws) < 3 and i + 1 < len(toks) and toks[i + 1][1] - cues[i][1] < 0.5:
            ws = ws + toks[i + 1][0]
        for t in heard.get(tuple(ws[:3]), []) if len(ws) >= 3 else []:
            if abs(t - a) <= REACH:
                out.append((a, t - a))
    return out


def _peak(offs: list[float], near: float | None = None) -> tuple[float, int]:
    """The offset most votes agree on, and how many do. near: of equal peaks, the one closest to this."""
    offs = sorted(offs)
    best, n = 0.0, 0
    for x in offs:
        i, j = bisect.bisect_left(offs, x - AGREE), bisect.bisect_right(offs, x + AGREE)
        m = _median(offs[i:j])
        if j - i > n or (j - i == n and near is not None and abs(m - near) < abs(best - near)):
            best, n = m, j - i
    return best, n


def measure(cues: list[tuple[float, float, str]], words: list[tuple[float, str]]) -> Clock | None:
    """The subtitle clock, or None when too little of the text was heard to tell.
    words: (start, normalised word) in film time."""
    votes = anchors(cues, words)
    blocks: dict[int, list[tuple[float, float]]] = {}
    for a, o in votes:
        blocks.setdefault(int(a // BLOCK), []).append((a, o))
    found: list[tuple[float, float, int]] = []
    prev = None
    for k in sorted(blocks):
        o, n = _peak([x[1] for x in blocks[k]], prev)
        if n >= MIN_BLOCK and n >= 0.4 * len(blocks[k]):
            at = _median([a for a, x in blocks[k] if abs(x - o) <= AGREE])
            found.append((at, o, n))
            prev = o
    total = sum(n for _a, _o, n in found)
    if total < MIN_TOTAL:
        return None
    line = _fit(found)
    if line is not None:
        # settle the line on the single votes near it
        a, b = line
        b_, near = b, [(t, o) for t, o in votes if abs(o - (a + b * t)) <= AGREE]
        a = _median([o - b_ * t for t, o in near])
        return Clock([(t, o) for t, o, _n in found], (a, b), len(near))
    return Clock([(t, o) for t, o, _n in found], None, total)


def _fit(found: list[tuple[float, float, int]]) -> tuple[float, float] | None:
    """A straight line through the blocks (median of the slopes between them), if it explains them."""
    if len(found) == 1:
        return found[0][1], 0.0
    span = found[-1][0] - found[0][0]
    slopes = [(o2 - o1) / (t2 - t1) for i, (t1, o1, _) in enumerate(found) for t2, o2, _n in found[i + 1:]
              if t2 - t1 >= 0.25 * span]
    b = _median(slopes) if slopes else 0.0
    a = _median([o - b * t for t, o, _n in found])
    ok = sum(1 for t, o, _n in found if abs(o - (a + b * t)) <= LINE_FIT)
    return (a, b) if ok >= LINE_SHARE * len(found) else None


def transcript_words(transcript: list[dict] | None) -> list[tuple[float, str]]:
    """The (start, word) list of a review's saved transcript: one word or one sentence per entry."""
    out = []
    for t in transcript or []:
        toks = [w for w in (normalize(x) for x in str(t.get("text") or "").split()) if w]
        a, b = float(t["start"]), float(t["end"])
        out += [(a + (b - a) * k / len(toks), w) for k, w in enumerate(toks)]
    out.sort(key=lambda x: x[0])
    return out


def shift_cues(cues: list[dict], transcript: list[dict] | None) -> tuple[list[dict], dict | None]:
    """The cues on the film's clock, and what was done (None: could not be measured, times unchanged).
    A moved cue keeps its time in the file as "file_start"."""
    if not cues or not transcript:
        return cues, None
    clock = measure([(float(c["start"]), float(c["end"]), c["text"]) for c in cues], transcript_words(transcript))
    if clock is None:
        return cues, None
    last = max(float(c["start"]) for c in cues)
    info = clock.info(last)
    if max(abs(clock(float(c["start"]))) for c in cues) < MIN_SHIFT:
        return cues, {**info, "moved": False}
    out = []
    for c in cues:
        a, b = float(c["start"]), float(c["end"])
        na = max(0.0, a + clock(a))
        out.append(dict(c, start=na, end=max(na + 0.05, b + clock(b)), file_start=a))
    # two lines on either side of a jump may now overlap or change places
    out.sort(key=lambda c: c["start"])
    return out, {**info, "moved": True}
