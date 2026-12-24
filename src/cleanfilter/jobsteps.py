"""The steps of a job, read from the lines the command prints: what is done, how far, how long still.

`plan` lists the steps a job will run given its options. `Progress.feed` moves them along from the log.
The percentage weighs each step by the time it is expected to take, only ever goes up, and stays below 100
until the job is over. The time left is shown only when there is something to base it on: how fast the step
that is running goes, and how long the steps after it took on this machine before (`StepTimes`).
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FFMPEG_TIME_RE = re.compile(r"time=(\d+):(\d+):(\d+(?:\.\d+)?)")
# '[whisper-progress] <backend> <model> <pos> / <dur> (<pos>s/<dur>s)' printed by both backends
WHISPER_RE = re.compile(r"\[whisper-progress\]\s+\S+\s+\S+\s+\S+\s+/\s+\S+\s+\(([\d.]+)/([\d.]+)s\)")
# '[nudity-progress] <n>/<total> frames <pos> / <dur> (<pos>s/<dur>s)', and the same from the scene scan
FRAMES_RE = re.compile(r"\[(nudity|scenes)-progress\]\s+\d+/\S+\s+frames\s+\S+\s+/\s+\S+\s+\(([\d.]+)/([\d.]+)s\)")
PERCENT_RE = re.compile(r":\s*(\d+)%")

# id: (label, seconds of work per minute of film). The seconds are from two-hour films on an RTX 3070 Ti and
# only set the weight of a step in the percentage; they are never shown as a time.
STEPS: dict[str, tuple[str, float]] = {
    "subs": ("Find listed words in the subtitles", 0.2),
    "sound": ("Read the film's sound", 1.5),
    "listen": ("Listen for listed words", 2.0),
    "dialogue": ("Listen to the dialogue channel", 1.2),
    "timing": ("Find the exact place of each word", 3.0),
    "nudity": ("Look for nudity", 3.0),
    "confirm": ("Look closer at each find", 2.0),
    "scenes": ("Look for sex scenes", 1.8),
    "crude": ("Look for crude lines", 1.0),
    "finish": ("Write the review", 0.5),
    "vsound": ("Read the film's sound", 1.5),
    "vlisten": ("Listen to the muted film", 2.0),
    "vclose": ("Listen closely to each mute", 1.0),
    "repair": ("Repair mutes and listen again", 1.0),
    "prepare": ("Prepare the mutes and cuts", 0.3),
    "encode": ("Make the picture and sound", 7.0),
    "copy": ("Make the sound, copy the picture", 0.4),     # never a step of its own: see Progress._copying
    "write": ("Add subtitles and save the file", 1.0),
    "plex": ("Ask Plex to scan", 0.05),
}
LANGUAGE = ("subs", "sound", "listen", "dialogue", "timing")
KEPT = "kept from the last job"
CHECK = ("vsound", "vlisten", "vclose")

SHORT_CHECK = 0.3        # seconds per minute of film: a mute check that only listens where the review changed
CREEP_MAX = 0.9          # a step that reports nothing is never taken to be further than this
ETA_MIN_SECONDS = 20.0   # a running step must have been measured this long, ...
ETA_MIN_PART = 0.02      # ... and have moved this far, before its speed counts
ETA_UNKNOWN_PART = 0.1   # the time left is not shown when more than this part of the rest was never timed here
TIMES_MIN_FILM = 300.0   # s: shorter films say little about a long one


def clock(s: float) -> str:
    s = max(0, int(s))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def _count(n: int | str, one: str, many: str | None = None) -> str:
    return f"{int(n)} {one if int(n) == 1 else many or one + 's'}"


def plan(kind: str, options: dict[str, Any] | None = None, plex_scan: bool = False) -> list[str]:
    """The ids of the steps this job is expected to run, in order."""
    o = options or {}
    if kind == "analyze":
        ids: list[str] = []
        if not o.get("no_profanity"):
            if str(o.get("source") or "").startswith("sub"):
                ids += ["subs"]
            else:
                ids += ["sound", "listen"] + (["dialogue"] if o.get("thorough") is not False else []) + ["timing"]
        if not o.get("no_nudity"):
            ids += ["nudity", "confirm"]
        if o.get("scenes", True):
            ids.append("scenes")
        if o.get("crude", True):
            ids.append("crude")
        return ids + ["finish"]
    if kind == "verify":
        return [*CHECK] + (["repair"] if o.get("fix") else [])
    fix = o.get("verify_fix", True)
    ids = [*CHECK, "repair"] if fix else []
    ids += ["prepare", "encode", "write"]
    if o.get("verify", True) and not fix:
        ids += CHECK
    return ids + (["plex"] if plex_scan else [])


class StepTimes:
    """How long each step took on this machine, in seconds per minute of film, kept between restarts."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.rates: dict[str, float] = {}
        if path is not None:
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                self.rates = {str(k): float(v) for k, v in raw.items() if 0 < float(v) < 36000}
            except (OSError, ValueError, TypeError, AttributeError):
                pass

    def learn(self, key: str, seconds: float, film_s: float) -> None:
        rate = seconds / (film_s / 60.0)
        old = self.rates.get(key)
        self.rates[key] = round(rate if old is None else (old + rate) / 2, 4)

    def save(self) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.rates, indent=2), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError:
            pass   # only the time left of the next job is lost


@dataclass
class Step:
    id: str
    label: str
    weight: float               # expected seconds per minute of film
    key: str                    # its name in StepTimes
    known: bool = False         # the weight was measured on this machine
    state: str = "waiting"      # waiting | running | done | skipped | stopped
    result: str | None = None
    detail: str | None = None
    started: float | None = None
    ended: float | None = None
    part: float | None = None   # 0..1 as reported; None = the step reports nothing
    first: tuple[float, float] | None = None   # (time, part) of the first report: the speed is measured from here
    last: tuple[float, float] | None = None

    def report(self, part: float, now: float) -> None:
        part = min(1.0, max(0.0, part))
        if self.part is not None and part <= self.part:
            return
        self.part = part
        self.last = (now, part)
        if self.first is None:
            self.first = self.last

    learn: bool = True          # False: a shortcut was taken, the time it took says nothing about the next film

    def ran(self, now: float) -> float:
        return 0.0 if self.started is None else max(0.0, (now if self.ended is None else self.ended) - self.started)

    def restart(self) -> None:
        self.part = self.first = self.last = None


class Progress:
    def __init__(self, kind: str, options: dict[str, Any] | None = None, cmd: list[str] | None = None,
                 plex_scan: bool = False, times: StepTimes | None = None) -> None:
        self.film_s = 0.0
        self.steps: list[Step] = []
        self._shown = 0.0
        self._tracks = 1      # audio tracks the mute check listens to, one after the other
        self._track = 0
        self._repaired = 0
        self._heard_tracks: set[str] = set()
        self._pass = 1        # how often the mute check listened to the whole film
        self._again = False   # listening once more to a few places: not the progress of the step
        self._times = times
        picture = cmd[cmd.index("--picture") + 1] if cmd and "--picture" in cmd[:-1] else ""
        for sid in plan(kind, options, plex_scan):
            label, weight = STEPS[sid]
            # copying the picture and converting it take very different times
            key = f"{sid} {picture}".strip() if sid == "encode" else sid
            rate = times.rates.get(key) if times else None
            self.steps.append(Step(sid, label, rate or weight, key, known=rate is not None))

    # ---- moving along
    def _get(self, sid: str) -> Step | None:
        return next((s for s in self.steps if s.id == sid), None)

    @property
    def current(self) -> Step | None:
        return next((s for s in self.steps if s.state == "running"), None)

    def _is(self, *ids: str) -> bool:
        cur = self.current
        return cur is not None and cur.id in ids

    def start(self, sid: str, now: float) -> bool:
        """Start a waiting step: the one before it is done, those jumped over were not needed."""
        s = self._get(sid)
        if s is None or s.state != "waiting":
            return False
        for o in self.steps:
            if o is s:
                break
            if o.state == "running":
                o.state, o.ended, o.detail = "done", now, None
            elif o.state == "waiting":
                o.state = "skipped"
        s.state, s.started = "running", now
        return True

    def begin(self, now: float) -> None:
        self._next(now)

    def _next(self, now: float) -> None:
        if self.current is None:
            s = next((s for s in self.steps if s.state == "waiting"), None)
            if s is not None:
                self.start(s.id, now)

    def close(self, ids: tuple[str, ...], now: float, result: str | None = None) -> None:
        """These steps are over (the ones that never ran were not needed); the next one starts."""
        ran = None
        for s in self.steps:
            if s.id not in ids:
                continue
            if s.state == "running":
                s.state, s.ended, s.detail = "done", now, None
            elif s.state == "waiting":
                s.state = "skipped"
            if s.state == "done":
                ran = s
        if ran is not None and result:
            ran.result = result + (f"; {ran.result}" if ran.result else "")
        self._next(now)

    def skip(self, ids: tuple[str, ...], why: str, now: float) -> None:
        for s in self.steps:
            if s.id in ids and s.state in ("waiting", "running"):
                s.state, s.result, s.detail, s.ended = "skipped", why, None, now if s.started is not None else None
        self._next(now)

    def end(self, now: float, ok: bool) -> None:
        """The job is over: finished, or stopped in the middle of a step."""
        self.percent(now)
        for s in self.steps:
            if s.state == "running":
                s.state, s.ended, s.detail = "done" if ok else "stopped", now, None
            elif s.state == "waiting" and ok:
                s.state = "skipped"

    # ---- reading the log
    def feed(self, line: str, now: float) -> None:
        cur = self.current
        m = WHISPER_RE.search(line)
        if m:
            self._heard(float(m.group(1)), float(m.group(2)), now)
            return
        m = FRAMES_RE.search(line)
        if m:
            sid, pos, dur = m.group(1), float(m.group(2)), float(m.group(3))
            self.start(sid, now)
            s = self._get(sid)
            if s is not None and s.state == "running" and dur > 0:
                s.report(pos / dur * (0.95 if sid == "scenes" else 1.0), now)
                s.detail = f"{clock(pos)} / {clock(dur)}"
            return
        if line.startswith("ffmpeg ") and self._is("prepare", "encode"):
            self.start("encode", now)
            s = self.current
            if s is not None and " -c:v copy " in line:     # from the clean copy, or the film's own picture as it is
                self._copying(s, True)
            return
        m = FFMPEG_TIME_RE.search(line)
        if m and self._is("prepare", "encode"):
            self.start("encode", now)
            t = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
            s = self.current
            if s is not None and self.film_s > 0:
                s.report(t / self.film_s, now)
                s.detail = f"{clock(min(t, self.film_s))} / {clock(self.film_s)}"
            return
        tag, _, rest = line.partition("] ")
        handler = {"[audio": self._audio, "[picture": self._picture, "[profanity": self._words, "[closepass": self._words, "[thorough": self._words,
                   "[whisper": self._words, "[scenes": self._scenes, "[crude": self._crude,
                   "[analyze": self._written, "[verify": self._check, "[verify-result": self._checked,
                   "[render": self._render}.get(tag)
        if handler is not None:
            handler(tag[1:], rest, now)
        elif tag.startswith("[nudity"):
            self._nudity(tag[1:], rest, now)
        elif tag == "[whisper.cpp" and cur is not None and rest.startswith("download "):
            pct = PERCENT_RE.search(rest)
            cur.detail = "downloading the speech model" + (f", {pct.group(1)}%" if pct else "")

    def _heard(self, pos: float, dur: float, now: float) -> None:
        if self.current is None or self._is("sound"):    # the sound was kept: nothing else says it is ready
            self.start("listen", now)
        s = self.current
        if s is None or dur <= 0:
            return
        if s.id == "repair" and self._pass > 1:
            s.detail = f"listening to the whole film again (pass {self._pass}): {clock(pos)} / {clock(dur)}"
            return
        if self._again and s.id == "vlisten":
            return
        if s.id in ("listen", "dialogue", "vlisten"):
            part = pos / dur
            s.report((max(0, self._track - 1) + part) / self._tracks if s.id == "vlisten" else part, now)
            s.detail = f"{clock(pos)} / {clock(dur)}"
        elif s.id in ("finish", "vsound", "prepare"):
            s.detail = "listening to the other speakers"

    def _audio(self, tag: str, rest: str, now: float) -> None:
        """The film's sound is opened by whichever step needs it first: decoded, or as an earlier job kept it."""
        s = self.current
        if s is None:
            return
        own = s.id in ("sound", "vsound")
        kept, decode = rest.startswith("using the kept audio"), rest.startswith("decoding audio track(s)")
        if own and (kept or decode):
            self._heard_tracks |= set(re.findall(r"\d+", rest))
            self._tracks = max(1, len(self._heard_tracks))
            s.learn = s.learn and not kept      # also with one track kept and one decoded
        if kept and own:
            s.result = KEPT
        elif decode:
            s.detail = None if own else "reading the film's sound"
            if own:
                s.result = None
        elif rest.startswith("decoded in"):
            s.detail = None
            if s.id == "sound":
                self.close(("sound",), now)

    def _picture(self, tag: str, rest: str, now: float) -> None:
        if rest.startswith("nothing in the picture changed"):
            self.start("encode", now)
            s = self.current
            if s is not None and s.id == "encode":
                self._copying(s, True)
                s.detail = "copying the picture"
        elif rest.startswith("encoding the picture again: "):
            self.start("encode", now)
            s = self.current
            if s is not None and s.id == "encode":
                if s.key == "copy":     # copying was tried and did not work out
                    self._copying(s, False)
                    s.restart()
                    s.learn = False
                s.result = "picture made again: " + rest.split(": ", 1)[1]

    def _copying(self, s: Step, on: bool) -> None:
        """Copying the picture takes seconds where encoding takes half an hour: another weight, another name in
        the times. Going back restores the encode's own."""
        if on == (s.key == "copy"):
            return
        if on:
            self._encode = (s.key, s.weight, s.known)
            rate = self._times.rates.get("copy") if self._times else None
            s.key, s.weight, s.known, s.result = "copy", rate or STEPS["copy"][1], rate is not None, "picture copied"
        else:
            s.key, s.weight, s.known = self._encode
            s.result = None

    def _words(self, tag: str, rest: str, now: float) -> None:
        cur = self.current
        if tag == "whisper":     # the route without the close look decodes and listens in one go
            if cur is not None and cur.id == "timing":      # the close look failed: the whole film once more
                cur.detail, cur.learn = "listening to the film again", False
            else:
                self.start("listen", now)
        elif rest.startswith("using the saved transcript"):
            self.skip(("sound", "listen", "dialogue"), "used what was heard last time", now)
        elif tag == "thorough" and rest.startswith("second pass on"):
            self.start("dialogue", now)
        elif tag == "closepass" and "listed words in the subtitles" in rest:
            self.start("timing", now)
        elif tag == "profanity":
            m = re.search(r": (\d+) mute segments", rest)
            if m:
                self.close(LANGUAGE, now, _count(m.group(1), "mute"))
        elif cur is not None and cur.id == "timing" and "words keep their timing" in rest:
            cur.learn = False
            if rest.endswith(", 0 to time"):
                cur.result = "places kept from the last analysis"
            else:
                cur.detail = rest

    def _nudity(self, tag: str, rest: str, now: float) -> None:
        if tag == "nudity":
            m = re.search(r": (\d+) segments from", rest)
            if m:
                self.close(("nudity", "confirm"), now, _count(m.group(1), "find"))
            return
        if tag == "nudity-confirm":
            self.start("confirm", now)
            m = re.match(r"(\d+)/(\d+)", rest)
            s = self._get("confirm")
            if m and s is not None and s.state == "running":
                s.report(int(m.group(1)) / max(1, int(m.group(2))), now)
                s.detail = f"{m.group(1)} of {m.group(2)}"
            return
        self.start("nudity", now)
        s = self._get("nudity")
        if tag == "nudity-download" and s is not None and s.state == "running":
            pct = PERCENT_RE.search(rest)
            s.detail = "downloading the picture model" + (f", {pct.group(1)}%" if pct else "")

    def _model_line(self, s: Step, rest: str) -> bool:
        if not rest.startswith("downloading model"):
            return False
        pct = PERCENT_RE.search(rest)
        s.detail = "downloading the model" + (f", {pct.group(1)}%" if pct else "")
        return True

    def _scenes(self, tag: str, rest: str, now: float) -> None:
        m = re.search(r": (\d+) segments \((\d+) suggested cuts?\)", rest)
        if m:
            self.close(("scenes",), now, _count(m.group(1), "find") + f", {_count(m.group(2), 'suggested cut')}")
            return
        self.start("scenes", now)
        s = self._get("scenes")
        if s is None or s.state != "running" or self._model_line(s, rest):
            return
        if rest.startswith("reading subtitles"):
            s.report(0.95, now)
            s.detail = "reading the subtitles"

    def _crude(self, tag: str, rest: str, now: float) -> None:
        m = re.search(r": (\d+) crude-sentence segments \((\d+) muted", rest)
        if m:
            self.close(("crude",), now, _count(m.group(1), "line") + f", {m.group(2)} muted")
            return
        if rest.startswith("WARNING: crude-line detection failed"):
            self.skip(("crude",), "could not run; see the log", now)
            return
        self.start("crude", now)
        s = self._get("crude")
        if s is None or s.state != "running" or self._model_line(s, rest):
            return
        pct = PERCENT_RE.search(rest)
        if rest.startswith("judging lines") and pct:
            s.detail = f"judging the lines, {pct.group(1)}%"
        elif rest.startswith(("reading subtitles", "scoring ", "timing ")):
            s.detail = rest

    def _written(self, tag: str, rest: str, now: float) -> None:
        m = re.search(r": (\d+) segments, status=", rest)
        if m:
            self.close(("finish",), now, _count(m.group(1), "item") + " to review")

    def _check(self, tag: str, rest: str, now: float) -> None:
        cur = self.current
        m = re.match(r"round (\d+): (.*)", rest)
        rn, what = (int(m.group(1)), m.group(2)) if m else (0, rest)
        if what.startswith("nothing changed since the last check"):
            self.skip((*CHECK, "repair"), "nothing changed since the last check", now)
        elif "changed since the last check: listening only there" in what:
            for s in self.steps:
                if s.id in ("vlisten", "vclose", "repair"):
                    s.learn, s.weight = False, min(s.weight, SHORT_CHECK)
            s = self._get("vlisten")
            if s is not None:
                s.result = "only where the review changed"
        elif what.startswith("listening to the whole film again"):
            self._pass += 1
            if cur is not None and cur.id == "repair":
                cur.detail = what
        elif what.startswith("building the clean audio") and rn == 1:
            self._track += 1
            self._again = False
            self.start("vlisten", now)
        elif what.startswith("listening again to") and self._is("vlisten"):
            self._again = True
            cur.detail = what
        elif what.startswith("the close check could not run") and self._track >= self._tracks and rn <= 1:
            s = self._get("vclose")
            if s is not None and s.state in ("waiting", "running"):
                s.state, s.result, s.detail = "skipped", "could not run; see the log", None
                s.ended = now if s.started is not None else None
        elif what.startswith("listening closely to") and self._is("vlisten", "vclose"):
            if self._track >= self._tracks:     # with more tracks, the next one is listened to first
                self.start("vclose", now)
            s = self.current
            if s is not None:
                s.detail = what.replace("listening closely to ", "")
        elif rn and "listed words still recognisable" in what:
            n = int(what.split(" ", 1)[0])
            if rn == 1:
                if not n:
                    self.skip(("repair",), "nothing to repair", now)
                self.close(CHECK, now, _count(n, "word") + " still heard" if n else "no listed word is heard")
            elif cur is not None and cur.id == "repair":
                cur.detail = f"round {rn}: {_count(n, 'word')} still heard"
        elif rn and what.startswith("widened/added"):
            self._repaired += int(re.sub(r"\D", "", what) or 0)
        elif what.startswith("could not run"):
            self.skip((*CHECK, "repair"), "could not run; see the log", now)

    def _checked(self, tag: str, rest: str, now: float) -> None:
        if not self._is("repair"):
            return
        try:
            res = json.loads(rest)
            left = int(res.get("remaining"))
        except (ValueError, TypeError, AttributeError):
            res, left = {}, None
        more = "; the last full pass still found some, there may be more" if left == 0 and res.get("settled") is False else ""
        self.close(("repair",), now, _count(self._repaired, "repair")
                   + ("" if left is None else ", no listed word is heard" if not left else f", {_count(left, 'word')} still heard") + more)

    def _render(self, tag: str, rest: str, now: float) -> None:
        cur = self.current
        if rest.startswith("the GPU decode / tone-map route failed") and cur is not None:
            cur.restart()
            cur.detail = "the graphics card could not do it; starting over on the processor"
        elif rest.startswith("picture and sound done"):
            self.close(("prepare", "encode"), now)
        elif rest.startswith("-> "):
            m = re.search(r"mutes=(\d+) cuts=(\d+) blanked=(\d+) blurs=(\d+)", rest)
            what = ""
            if m:
                mutes, cuts, blanked, blurs = m.groups()
                what = ", ".join([_count(mutes, "mute")] + [_count(n, w) for n, w in (
                    (cuts, "cut"), (blanked, "blanked scene"), (blurs, "blur")) if int(n)])
            self.close(("prepare", "encode", "write"), now, what)

    # ---- how far, and how long still
    def _expected(self, s: Step) -> float:
        return s.weight * self.film_s / 60.0

    def percent(self, now: float) -> float:
        total = sum(s.weight for s in self.steps if s.state != "skipped")
        done = 0.0
        for s in self.steps:
            if s.state == "done":
                done += s.weight
            elif s.state == "running":
                part = s.part
                if part is None:
                    want = self._expected(s)
                    part = min(CREEP_MAX, s.ran(now) / want) if want > 0 else 0.0
                done += s.weight * part
        if total > 0:
            self._shown = max(self._shown, min(99.0, 100.0 * done / total))
        return self._shown

    def _step_left(self, s: Step, now: float) -> float | None:
        if s.first is not None and s.last is not None:
            took, moved = s.last[0] - s.first[0], s.last[1] - s.first[1]
            if took >= ETA_MIN_SECONDS and moved >= ETA_MIN_PART:
                left = (1.0 - s.last[1]) * took / moved - (now - s.last[0])
                return max(0.0, left)
        if s.known and self.film_s > 0:
            left = self._expected(s) - s.ran(now)
            return left if left > 0 else None    # longer than ever before: nobody knows
        return None

    def left(self, now: float) -> tuple[float | None, float | None]:
        """(seconds left for the job, seconds left for the running step); None where there is no basis."""
        cur = self.current
        if cur is None:
            return None, None
        step = self._step_left(cur, now)
        if step is None or self.film_s <= 0:
            return None, step
        later = [s for s in self.steps if s.state == "waiting"]
        rest = sum(self._expected(s) for s in later)
        unknown = sum(self._expected(s) for s in later if not s.known)
        if unknown > ETA_UNKNOWN_PART * (step + rest):
            return None, step
        return step + rest, step

    def learn(self, times: StepTimes) -> None:
        """Remember how long the steps of a finished job took."""
        if self.film_s < TIMES_MIN_FILM:
            return
        for s in self.steps:
            if s.id in ("timing", "crude", "finish") and any(o.id == "listen" and o.state == "skipped" for o in self.steps):
                continue    # with a saved transcript only what is new is timed and listened to
            if s.learn and s.state == "done" and s.ended is not None:
                times.learn(s.key, s.ran(s.ended), self.film_s)
        times.save()

    def stage(self) -> str:
        s = self.current
        return "" if s is None else s.label + (f": {s.detail}" if s.detail else "")

    def as_list(self, now: float | None = None) -> list[dict[str, Any]]:
        now = time.monotonic() if now is None else now
        return [{"id": s.id, "label": s.label, "state": s.state, "result": s.result, "detail": s.detail,
                 "percent": None if s.part is None or s.state != "running" else round(100 * s.part),
                 "seconds": None if s.started is None else round(s.ran(now))}
                for s in self.steps]
