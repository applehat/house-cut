"""Automatic analysis of new media at or above a chosen age rating.

Nothing here renders anything. A watcher periodically scans the library roots, waits for new
files to stop growing, looks up their age rating (see `ratings.py`) and, when the rating is at or
above the owner's threshold, queues an ordinary *analyze* job. The result lands in the normal
review queue and still needs the owner's approval.

The feature is off by default and only ever looks at media that appears *after* it is switched
on. Existing media is only queued through an explicit, confirmed "queue existing" action.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import review
from .ratings import MOVIE_SCALE, TV_SCALE, RatingInfo, RatingService, meets_threshold
from .render import edition_output_path

SETTINGS_FILE = "auto-analyze.json"
STATE_FILE = "auto-analyze-state.json"

STABLE_SECONDS = 120.0  # a file must be unchanged (size and mtime) this long before it is queued
PLEX_GRACE_SECONDS = 30 * 60  # give Plex this long to scan a new file before treating it as unknown
PLEX_RECHECK_SECONDS = 300.0
DEFAULT_INTERVAL = 120.0
HISTORY_MAX = 40

ANALYZE_OPTION_DEFAULTS: dict[str, Any] = {
    "source": "whisper", "model": None, "backend": None, "tiers": "default",
    "no_profanity": False, "no_nudity": False, "scenes": True, "crude": True, "thorough": None,
    "fps": 2.0, "threshold": 0.45, "policy": "auto",
}

_EXTRAS_DIRS = {
    "extras", "trailers", "featurettes", "behind the scenes", "deleted scenes", "interviews",
    "scenes", "shorts", "other", "samples", "sample",
}
_EXTRAS_SUFFIX_RE = re.compile(
    r"(?:[-_. ](?:trailer|featurette|behindthescenes|deleted|interview|scene|short|other|sample))$", re.I
)


# ------------------------------------------------------------------ settings
@dataclass
class AutoSettings:
    enabled: bool = False
    movie_threshold: str = "PG-13"
    tv_threshold: str = "TV-14"
    unknown_policy: str = "skip"  # "skip" (show only) | "analyze"
    libraries: list[str] = field(default_factory=list)  # empty = every library
    options: dict[str, Any] = field(default_factory=lambda: dict(ANALYZE_OPTION_DEFAULTS))
    quiet_enabled: bool = False
    quiet_start: str = "23:00"
    quiet_end: str = "07:00"
    allow_during_user_job: bool = False
    enabled_since: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled, "movie_threshold": self.movie_threshold,
            "tv_threshold": self.tv_threshold, "unknown_policy": self.unknown_policy,
            "libraries": list(self.libraries), "options": dict(self.options),
            "quiet_enabled": self.quiet_enabled, "quiet_start": self.quiet_start,
            "quiet_end": self.quiet_end, "allow_during_user_job": self.allow_during_user_job,
            "enabled_since": self.enabled_since,
        }


_HHMM = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")


def merge_settings(cur: AutoSettings, patch: dict[str, Any]) -> AutoSettings:
    """Apply a partial update, validating every field. Raises ValueError with a readable message."""
    d = cur.to_dict()
    d["options"] = dict(cur.options)
    for k, v in patch.items():
        if k == "enabled_since":
            continue  # managed by the watcher
        if k not in d:
            raise ValueError(f"Unknown setting {k!r}")
        if k == "options":
            if not isinstance(v, dict):
                raise ValueError("options must be an object")
            for ok, ov in v.items():
                if ok not in ANALYZE_OPTION_DEFAULTS:
                    raise ValueError(f"Unknown analysis option {ok!r}")
                d["options"][ok] = ov
        else:
            d[k] = v
    if d["movie_threshold"] not in MOVIE_SCALE:
        raise ValueError(f"movie_threshold must be one of {', '.join(MOVIE_SCALE)}")
    if d["tv_threshold"] not in TV_SCALE:
        raise ValueError(f"tv_threshold must be one of {', '.join(TV_SCALE)}")
    if d["unknown_policy"] not in ("skip", "analyze"):
        raise ValueError("unknown_policy must be 'skip' or 'analyze'")
    if not isinstance(d["libraries"], list) or not all(isinstance(x, str) for x in d["libraries"]):
        raise ValueError("libraries must be a list of names")
    for key in ("quiet_start", "quiet_end"):
        if not isinstance(d[key], str) or not _HHMM.match(d[key]):
            raise ValueError(f"{key} must be HH:MM (24 hour)")
    for key in ("enabled", "quiet_enabled", "allow_during_user_job"):
        d[key] = bool(d[key])
    o = d["options"]
    if o.get("source") not in ("whisper", "subtitles", "auto", "both"):
        raise ValueError("options.source must be whisper, subtitles, auto or both")
    if o.get("backend") not in (None, "", "auto", "whispercpp", "faster-whisper"):
        raise ValueError("options.backend is not a known backend")
    try:
        o["fps"] = float(o["fps"])
        o["threshold"] = float(o["threshold"])
    except (TypeError, ValueError):
        raise ValueError("options.fps and options.threshold must be numbers") from None
    if not 0.1 <= o["fps"] <= 5 or not 0.05 <= o["threshold"] <= 0.99:
        raise ValueError("options.fps must be 0.1-5 and options.threshold 0.05-0.99")
    for key in ("no_profanity", "no_nudity", "scenes", "crude"):
        o[key] = bool(o[key])
    if o.get("thorough") not in (None, True, False):
        raise ValueError("options.thorough must be true, false or null (automatic)")
    if o["no_profanity"] and o["no_nudity"] and not o["scenes"] and not o["crude"]:
        raise ValueError("Choose at least one thing to detect")
    return AutoSettings(**d)


# ------------------------------------------------------------------ pure helpers
def decide(info: RatingInfo, settings: AutoSettings) -> tuple[bool, str]:
    """(should analyse, short why) for a rated item."""
    if info.rating is None:
        return settings.unknown_policy == "analyze", "rating unknown"
    threshold = settings.movie_threshold if info.kind == "movie" else settings.tv_threshold
    return bool(meets_threshold(info.rating, threshold)), f"rated {info.rating}"


def in_quiet_hours(settings: AutoSettings, now: float | None = None) -> bool:
    if not settings.quiet_enabled:
        return False
    t = time.localtime(now if now is not None else time.time())
    cur = t.tm_hour * 60 + t.tm_min

    def mins(s: str) -> int:
        h, m = s.split(":")
        return int(h) * 60 + int(m)
    a, b = mins(settings.quiet_start), mins(settings.quiet_end)
    if a == b:
        return False
    return (a <= cur < b) if a < b else (cur >= a or cur < b)


class StableTracker:
    """A file counts as finished once its size and mtime have not changed for `stable_seconds`."""

    def __init__(self, stable_seconds: float = STABLE_SECONDS) -> None:
        self.stable_seconds = stable_seconds
        self._seen: dict[str, tuple[int, float, float]] = {}  # path -> (size, mtime, unchanged since)
        self.first_seen: dict[str, float] = {}

    def observe(self, path: str, size: int, mtime: float, now: float) -> bool:
        self.first_seen.setdefault(path, now)
        prev = self._seen.get(path)
        if prev is None or prev[0] != size or prev[1] != mtime:
            self._seen[path] = (size, mtime, now)
            return False
        return (now - prev[2]) >= self.stable_seconds and (now - mtime) >= self.stable_seconds

    def forget(self, path: str) -> None:
        self._seen.pop(path, None)
        self.first_seen.pop(path, None)


def extras_reason(path: Path) -> str | None:
    """Plex-style extras (trailers, featurettes, ...) are never analysed automatically."""
    for part in path.parts[:-1]:
        if part.lower() in _EXTRAS_DIRS:
            return f"extras folder ({part})"
    if path.stem.lower() == "sample" or _EXTRAS_SUFFIX_RE.search(path.stem):
        return "extra/trailer file name"
    return None


# ------------------------------------------------------------------ watcher
EnqueueFn = Callable[[dict[str, Any], dict[str, Any], str], dict[str, Any]]


class AutoAnalyzer:
    def __init__(
        self,
        *,
        index: Any,  # web.LibraryIndex
        jobs: Any,  # jobs.JobQueue
        ratings: RatingService,
        web_settings: Any,  # web.WebSettings (review_dir, output_dir, edition)
        enqueue: EnqueueFn,
        config_dir: Path,
        clock: Callable[[], float] = time.time,
        stable_seconds: float = STABLE_SECONDS,
        interval: float | None = None,
    ) -> None:
        self.index, self.jobs, self.ratings, self.web = index, jobs, ratings, web_settings
        self._enqueue = enqueue
        self.config_dir = Path(config_dir)
        self.clock = clock
        self.interval = interval if interval is not None else float(
            os.environ.get("CLEANFILTER_AUTO_INTERVAL") or DEFAULT_INTERVAL
        )
        self.tracker = StableTracker(stable_seconds)
        self._lock = threading.RLock()
        self._tick_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_plex_try = 0.0
        self.last_tick: float | None = None
        self.last_error: str | None = None
        self.settings = AutoSettings()
        self._seen: set[str] = set()
        self._backlog: list[dict[str, Any]] = []
        self._history: list[dict[str, Any]] = []
        self._left_alone: set[str] = set()  # analysis cancelled by the user since the app started
        self._load()

    # -- persistence
    @property
    def settings_path(self) -> Path:
        return self.config_dir / SETTINGS_FILE

    @property
    def state_path(self) -> Path:
        return self.config_dir / STATE_FILE

    def _read(self, p: Path) -> dict[str, Any]:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _write(self, p: Path, data: dict[str, Any]) -> None:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp, p)

    def _load(self) -> None:
        raw = self._read(self.settings_path)
        if raw:
            try:
                s = merge_settings(AutoSettings(), {k: v for k, v in raw.items() if k != "enabled_since"})
                s.enabled_since = raw.get("enabled_since")
                self.settings = s
            except ValueError:
                self.settings = AutoSettings()  # corrupt file: fall back to safe defaults (off)
        st = self._read(self.state_path)
        self._seen = {p for p in st.get("seen", []) if isinstance(p, str)}
        self._backlog = [b for b in st.get("backlog", []) if isinstance(b, dict) and b.get("path")]
        self._history = [h for h in st.get("history", []) if isinstance(h, dict)][-HISTORY_MAX:]

    def _save_state(self) -> None:
        self._write(self.state_path, {"seen": sorted(self._seen), "backlog": self._backlog, "history": self._history})

    # -- settings
    def get_settings(self) -> AutoSettings:
        with self._lock:
            return self.settings

    def update_settings(self, patch: dict[str, Any]) -> AutoSettings:
        with self._lock:
            new = merge_settings(self.settings, patch)
            new.enabled_since = self.settings.enabled_since
            switching_on = new.enabled and not self.settings.enabled
            if switching_on:
                # only media that appears from now on is considered: remember everything present now
                self.index.scan()
                self._seen = {str(it["path"]) for it in self.index.all_items()}
                self._backlog = []
                self.tracker = StableTracker(self.tracker.stable_seconds)
                new.enabled_since = self.clock()
                self._history = []
                self._save_state()
            elif not new.enabled and self.settings.enabled:
                self._backlog = []  # switching off cancels anything not yet submitted
                self._save_state()
            self.settings = new
            self._write(self.settings_path, new.to_dict())
            return new

    # -- eligibility
    def skip_reason(self, item: dict[str, Any]) -> str | None:
        p: Path = item["path"]
        r = extras_reason(Path(item["rel_path"]))
        if r:
            return r
        if "{edition-" in p.name.lower():
            return "is a rendered edition"
        if review.review_path_for(p, self.web.review_dir).exists():
            return "already has a review"
        same = edition_output_path(p, self.web.edition, None)
        sep = self.web.effective_output_dir("separate-dir")
        if same.exists() or (sep and edition_output_path(p, self.web.edition, sep).exists()):
            return "already has a clean edition"
        return None

    def _library_ok(self, item: dict[str, Any], s: AutoSettings) -> bool:
        return not s.libraries or item["library"] in s.libraries

    def _remember(self, item: dict[str, Any], decision: str, reason: str) -> None:
        self._history.append({
            "path": str(item["path"]), "name": item["name"], "decision": decision,
            "reason": reason, "at": self.clock(),
        })
        del self._history[:-HISTORY_MAX]

    def leave_alone(self, item: dict[str, Any]) -> None:
        """The user cancelled this film's analysis: the watcher must not queue it again by itself."""
        key = str(item["path"])
        with self._lock:
            self._left_alone.add(key)   # also stops a tick that is running right now
            self._seen.add(key)
            self._backlog = [b for b in self._backlog if b["path"] != key]
            if self.settings.enabled:
                self._remember(item, "not queued", "you cancelled its analysis")
            self._save_state()

    # -- the watcher tick
    def tick(self) -> dict[str, Any]:
        """One pass: detect new stable files, decide, and submit at most one job."""
        with self._tick_lock:
            s = self.settings
            summary: dict[str, Any] = {"enabled": s.enabled, "detected": 0, "waiting": 0, "queued": None}
            if not s.enabled:
                return summary
            now = self.clock()
            self.last_tick = now
            try:
                self.index.scan()
                self._refresh_plex_if_due(now)
                self._detect(s, now, summary)
                summary["queued"] = self._feed(s, now)
                self.last_error = None
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                summary["error"] = self.last_error
            with self._lock:
                self._save_state()
            return summary

    def _refresh_plex_if_due(self, now: float) -> None:
        if not self.ratings.plex_available():
            return
        waiting_for_plex = any(
            now - first < PLEX_GRACE_SECONDS for first in self.tracker.first_seen.values()
        )
        if waiting_for_plex and now - self._last_plex_try >= PLEX_RECHECK_SECONDS:
            self._last_plex_try = now
            self.ratings.refresh_plex(force=True)
        else:
            self.ratings.refresh_plex()  # honours its own TTL

    def _detect(self, s: AutoSettings, now: float, summary: dict[str, Any]) -> None:
        for item in self.index.all_items():
            key = str(item["path"])
            if key in self._seen:
                continue
            if not self._library_ok(item, s):
                self._seen.add(key)
                continue
            why = self.skip_reason(item)
            if why:
                self._seen.add(key)
                self._remember(item, "skipped", why)
                continue
            try:
                st = Path(key).stat()
            except OSError:
                continue
            if not self.tracker.observe(key, st.st_size, st.st_mtime, now):
                summary["waiting"] += 1
                continue
            info = self.ratings.lookup(item["path"])
            if (
                info.rating is None and self.ratings.plex_available()
                and now - self.tracker.first_seen.get(key, now) < PLEX_GRACE_SECONDS
            ):
                summary["waiting"] += 1  # Plex may not have scanned it yet
                continue
            ok, why = decide(info, s)
            self._seen.add(key)
            self.tracker.forget(key)
            summary["detected"] += 1
            if ok:
                self._backlog.append({"path": key, "reason": f"new, {why}"})
            else:
                self._remember(item, "not queued", why)

    def _gate(self, s: AutoSettings, now: float) -> str | None:
        """Why nothing may be queued right now, or None."""
        if in_quiet_hours(s, now):
            return "quiet hours"
        if self.jobs.active_jobs(origin="auto"):
            return "an automatic job is already queued or running"
        if not s.allow_during_user_job and self.jobs.active_jobs(origin="user"):
            return "a job started by you is running"
        return None

    def _feed(self, s: AutoSettings, now: float) -> str | None:
        """Submit the next backlog entry if the gates allow. Returns its path or None."""
        while self._backlog and not self._gate(s, now):
            entry = self._backlog.pop(0)
            item = next((i for i in self.index.all_items() if str(i["path"]) == entry["path"]), None)
            if item is None or not Path(entry["path"]).exists() or entry["path"] in self._left_alone:
                continue
            why = self.skip_reason(item)
            if why:  # a review or clean edition appeared meanwhile (e.g. the user analysed it)
                self._remember(item, "skipped", why)
                continue
            try:
                self._enqueue(item, dict(s.options), entry["reason"])
            except Exception as exc:
                self.last_error = f"could not queue {item['name']}: {exc}"
                self._remember(item, "error", str(exc))
                continue
            self._remember(item, "queued", entry["reason"])
            return entry["path"]
        return None

    # -- existing media (explicit, confirmed)
    def preview_existing(self) -> dict[str, Any]:
        s = self.settings
        self.index.scan()
        try:
            self.ratings.refresh_plex()
        except Exception:
            pass
        queued_paths = {b["path"] for b in self._backlog}
        by_rating: dict[str, int] = {}
        names: list[str] = []
        paths: list[tuple[str, str]] = []
        unknown_skipped = 0
        for item in self.index.all_items():
            key = str(item["path"])
            if key in queued_paths or not self._library_ok(item, s) or self.skip_reason(item):
                continue
            if self.jobs.active_for_video(item["id"]):
                continue
            info = self.ratings.lookup(item["path"])
            ok, why = decide(info, s)
            if info.rating is None and not ok:
                unknown_skipped += 1
            if not ok:
                continue
            by_rating[info.rating or "unknown"] = by_rating.get(info.rating or "unknown", 0) + 1
            names.append(item["name"])
            paths.append((key, f"existing, {why}"))
        return {"count": len(paths), "by_rating": by_rating, "sample": names[:10],
                "unknown_skipped": unknown_skipped, "_paths": paths}

    def queue_existing(self, expected_count: int | None = None) -> dict[str, Any]:
        with self._tick_lock:
            prev = self.preview_existing()
            if expected_count is not None and prev["count"] != expected_count:
                raise ValueError(
                    f"The number of matching items changed from {expected_count} to {prev['count']}; review and confirm again"
                )
            with self._lock:
                for key, reason in prev["_paths"]:
                    self._left_alone.discard(key)   # asked for again
                    self._backlog.append({"path": key, "reason": reason})
                self._save_state()
            return {"queued": prev["count"], "by_rating": prev["by_rating"]}

    # -- status
    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "backlog": len(self._backlog),
                "waiting_for_stable": len(self.tracker.first_seen),
                "last_tick": self.last_tick,
                "last_error": self.last_error,
                "history": list(reversed(self._history[-15:])),
                "quiet_now": in_quiet_hours(self.settings, self.clock()),
                "interval": self.interval,
            }

    # -- thread
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="cleanfilter-autoanalyze", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                self.tick()
            except Exception as exc:  # the watcher must never die
                self.last_error = f"{type(exc).__name__}: {exc}"
