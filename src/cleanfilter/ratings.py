"""Age ratings for library items: parsing, ordering and lookup.

Sources, in order of preference (all free, all local to the owner's own setup):

1. The Plex server's own metadata (``contentRating``), matched to a file by path. Needs
   ``PLEX_URL`` / ``PLEX_TOKEN`` (the same variables as the library scan trigger).
2. A Kodi/Jellyfin style ``.nfo`` file next to the media (``<mpaa>`` / ``<certification>``).

Only the US film (MPAA) and US TV (TV Parental Guidelines) scales are understood. A rating from
any other country, or an unfamiliar string, is reported as *unknown* instead of being guessed.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from . import plex

# Ordered scales (mildest first). The shared ``level`` lets a TV rating be compared with a film
# threshold and the other way round (TV-14 is treated like PG-13, TV-MA like R).
MOVIE_SCALE = ["G", "PG", "PG-13", "R", "NC-17", "Unrated"]
TV_SCALE = ["TV-Y", "TV-Y7", "TV-G", "TV-PG", "TV-14", "TV-MA"]

_LEVELS: dict[str, int] = {
    "TV-Y": 0, "TV-Y7": 1,
    "G": 2, "TV-G": 2,
    "PG": 3, "TV-PG": 3,
    "PG-13": 4, "TV-14": 4,
    "R": 5, "TV-MA": 5,
    "NC-17": 6,
    "Unrated": 7,
}

_ALIASES = {
    "TVY": "TV-Y", "TVY7": "TV-Y7", "TVY7FV": "TV-Y7", "TVG": "TV-G", "TVPG": "TV-PG",
    "TV14": "TV-14", "TVMA": "TV-MA",
    "PG13": "PG-13", "NC17": "NC-17",
    "NR": "Unrated", "NOTRATED": "Unrated", "UNRATED": "Unrated", "UR": "Unrated",
    "NOTRATEDUNRATED": "Unrated",
}
_US_PREFIX = re.compile(r"^(?:us|usa|united\s*states(?:\s*of\s*america)?)\s*[:/]\s*", re.I)
_OTHER_PREFIX = re.compile(r"^[A-Za-z][A-Za-z ]{0,30}\s*[:/]\s*\S")  # "gb/15", "Germany:12", "de/FSK 12"


def scale_for(label: str | None) -> str | None:
    if label in MOVIE_SCALE:
        return "movie"
    if label in TV_SCALE:
        return "tv"
    return None


def level_of(label: str | None) -> int | None:
    return _LEVELS.get(label or "")


def parse_rating(raw: Any) -> str | None:
    """Normalise a raw rating string to a known label, or None (unknown / another country)."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    m = _US_PREFIX.match(s)
    if m:
        s = s[m.end():].strip()
    elif _OTHER_PREFIX.match(s):
        return None  # e.g. "gb/15": a different country's scale, do not guess
    s = re.sub(r"^rated\s+", "", s, flags=re.I)
    s = re.sub(r"\s+(for|due to|with)\b.*$", "", s, flags=re.I)  # "R for violence"
    key = re.sub(r"[\s_.\-/]+", "", s).upper()
    if key in _ALIASES:
        return _ALIASES[key]
    for label in _LEVELS:
        if re.sub(r"[\s_.\-/]+", "", label).upper() == key:
            return label
    m2 = re.match(r"^(TV(?:Y7|Y|G|PG|14|MA))(?:[A-Z]{1,5})?$", key)  # TV-14-DLSV, TV-MA-LS
    if m2:
        return _ALIASES.get(m2.group(1)) or ("TV-" + m2.group(1)[2:])
    return None


def meets_threshold(label: str | None, threshold: str | None) -> bool | None:
    """True if ``label`` is at or above ``threshold``; None if either is unknown."""
    a, b = level_of(label), level_of(threshold)
    if a is None or b is None:
        return None
    return a >= b


# ------------------------------------------------------------------ .nfo files
_NFO_TAGS = ("mpaa", "certification", "contentrating")


def parse_nfo(text: str) -> str | None:
    """First usable rating from an NFO document (Kodi/Jellyfin/Emby style)."""
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        # some tools write junk before the XML declaration or several roots; fall back to a regex
        found = []
        for tag in _NFO_TAGS:
            found += re.findall(rf"<{tag}>\s*([^<]*?)\s*</{tag}>", text, re.I)
        return _first_parsed(found)
    vals: list[str] = []
    for tag in _NFO_TAGS:
        for el in root.iter(tag):
            if el.text:
                vals.append(el.text)
    # Kodi allows a comma separated list ("US:R, DE:16"): try every part
    parts: list[str] = []
    for v in vals:
        parts += [p for p in re.split(r"[,|;]", v) if p.strip()]
    return _first_parsed(parts)


def _first_parsed(values: list[str]) -> str | None:
    for v in values:
        label = parse_rating(v)
        if label:
            return label
    return None


def nfo_candidates(video: Path) -> list[Path]:
    """NFO files that describe this video: same name, movie.nfo, tvshow.nfo up the tree."""
    out = [video.with_suffix(".nfo"), video.parent / "movie.nfo"]
    for parent in list(video.parents)[:2]:  # episode: season folder, then the show folder
        out.append(parent / "tvshow.nfo")
    return out


def rating_from_nfo(video: Path) -> str | None:
    for p in nfo_candidates(video):
        try:
            if p.is_file() and p.stat().st_size < 1_000_000:
                label = parse_nfo(p.read_text(encoding="utf-8", errors="replace"))
                if label:
                    return label
        except OSError:
            continue
    return None


# ------------------------------------------------------------------ kind
_EPISODE_RE = re.compile(r"(?:\bS\d{1,3}[ ._-]?E\d{1,3}\b|\b\d{1,2}x\d{2,3}\b)", re.I)


def guess_kind(video: Path) -> str:
    """'episode' for SxxEyy style names, else 'movie' (used when Plex has no opinion)."""
    return "episode" if _EPISODE_RE.search(video.name) else "movie"


# ------------------------------------------------------------------ Plex
def _norm_parts(path: str) -> list[str]:
    return [p for p in re.split(r"[\\/]+", str(path).strip().lower()) if p and not re.fullmatch(r"[a-z]:", p)]


def _common_suffix(a: list[str], b: list[str]) -> int:
    n = 0
    while n < len(a) and n < len(b) and a[-1 - n] == b[-1 - n]:
        n += 1
    return n


PlexFetch = Callable[[str], dict]


def default_plex_fetch(url: str, token: str, timeout: float = 20.0) -> PlexFetch:
    def fetch(path_and_query: str) -> dict:
        req = urllib.request.Request(
            url.rstrip("/") + path_and_query,
            headers={"X-Plex-Token": token, "Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    return fetch


def _paged(fetch: PlexFetch, path: str, page: int = 200) -> list[dict]:
    """All Metadata entries of a Plex listing, using X-Plex-Container-Start/Size query paging."""
    out: list[dict] = []
    start = 0
    sep = "&" if "?" in path else "?"
    while True:
        data = fetch(f"{path}{sep}X-Plex-Container-Start={start}&X-Plex-Container-Size={page}")
        mc = data.get("MediaContainer", {}) or {}
        items = mc.get("Metadata", []) or []
        out += items
        total = mc.get("totalSize", mc.get("size", len(items)))
        start += len(items)
        if not items or start >= int(total or 0):
            return out


def fetch_plex_index(fetch: PlexFetch) -> dict[str, Any]:
    """Pull (file, rating) pairs and show folders from Plex. Documented endpoints only:

    ``/library/sections``; ``/library/sections/{key}/all?type=1`` (movies, with Media.Part.file);
    ``type=2`` (shows, with Location.path and the show's contentRating) and ``type=4`` (episodes,
    Media.Part.file; contentRating when Plex provides it, else the show's is used).
    """
    sections = (fetch("/library/sections").get("MediaContainer", {}) or {}).get("Directory", []) or []
    files: list[dict[str, Any]] = []
    shows: list[dict[str, Any]] = []
    for sec in sections:
        key, stype = str(sec.get("key", "")), sec.get("type")
        if not key or stype not in ("movie", "show"):
            continue
        if stype == "movie":
            for md in _paged(fetch, f"/library/sections/{urllib.parse.quote(key)}/all?type=1"):
                raw = md.get("contentRating")
                for media in md.get("Media", []) or []:
                    for part in media.get("Part", []) or []:
                        if part.get("file"):
                            files.append({"file": part["file"], "raw": raw, "kind": "movie"})
        else:
            for md in _paged(fetch, f"/library/sections/{urllib.parse.quote(key)}/all?type=2"):
                raw = md.get("contentRating")
                for loc in md.get("Location", []) or []:
                    if loc.get("path"):
                        shows.append({"dir": loc["path"], "raw": raw})
            for md in _paged(fetch, f"/library/sections/{urllib.parse.quote(key)}/all?type=4"):
                raw = md.get("contentRating")
                for media in md.get("Media", []) or []:
                    for part in media.get("Part", []) or []:
                        if part.get("file"):
                            files.append({"file": part["file"], "raw": raw, "kind": "episode"})
    return {"fetched_at": time.time(), "files": files, "shows": shows}


class PlexIndex:
    """Path-matching over a fetched Plex index (Plex's paths differ from this app's mounts)."""

    def __init__(self, data: dict[str, Any] | None = None, path_map: list[dict[str, str]] | None = None) -> None:
        data = data or {}
        self._map = path_map or []
        self.fetched_at: float = float(data.get("fetched_at") or 0)
        self.data = {"fetched_at": self.fetched_at, "files": data.get("files") or [], "shows": data.get("shows") or []}
        self._by_name: dict[str, list[tuple[list[str], dict[str, Any]]]] = {}
        for f in self.data["files"]:
            parts = _norm_parts(self._local(f.get("file", "")))
            if parts:
                self._by_name.setdefault(parts[-1], []).append((parts, f))
        self._shows = [(_norm_parts(self._local(s.get("dir", ""))), s) for s in self.data["shows"] if s.get("dir")]

    def _local(self, path: str) -> str:
        if not self._map or not path:
            return path
        from .plexauth import to_local
        return to_local(path, self._map)

    def __bool__(self) -> bool:
        return bool(self.data["files"] or self.data["shows"])

    def match(self, video: Path) -> tuple[str | None, str | None]:
        """(raw rating string, kind) for the file, or (None, None) when Plex has no match."""
        parts = _norm_parts(str(video))
        if not parts:
            return None, None
        cands = self._by_name.get(parts[-1], [])
        scored = [(_common_suffix(parts, cparts), f) for cparts, f in cands]
        top = max((n for n, _ in scored), default=0)
        if top == 0:
            return None, None
        best = [f for n, f in scored if n == top]
        if len({(f.get("raw"), f.get("kind")) for f in best}) > 1:
            return None, None  # same file name in several places with different ratings: do not guess
        f = best[0]
        raw = f.get("raw")
        if raw or f.get("kind") != "episode":
            return raw, f.get("kind")
        return self._show_rating(parts), "episode"  # episode without its own rating: use its show's

    def _show_rating(self, parts: list[str]) -> str | None:
        best_len, raw = 0, None
        for sparts, s in self._shows:
            n = len(sparts)
            if n:
                # the show folder's own name must appear in the file's ancestry, with matching parents
                for i in range(len(parts) - 1):
                    if parts[i] == sparts[-1]:
                        k = _common_suffix(parts[: i + 1], sparts)
                        if k > best_len:
                            best_len, raw = k, s.get("raw")
        return raw


# ------------------------------------------------------------------ service
@dataclass
class RatingInfo:
    rating: str | None  # normalised label or None
    raw: str | None  # what the source said (kept so "unknown" can show why)
    source: str | None  # "plex" | "nfo" | None
    kind: str  # "movie" | "episode"

    def to_dict(self) -> dict[str, Any]:
        return {
            "rating": self.rating, "raw": self.raw, "source": self.source, "kind": self.kind,
            "level": level_of(self.rating), "scale": scale_for(self.rating),
        }


class RatingService:
    """Resolves ratings without ever blocking on the network in `lookup`.

    The Plex index is refreshed explicitly (`refresh_plex`, from a background thread) and cached
    on disk so ratings are still shown after a restart or when Plex is down.
    """

    PLEX_TTL = 6 * 3600

    def __init__(self, cache_path: Path | None = None, plex_fetch: PlexFetch | None = None) -> None:
        self.cache_path = cache_path
        self._fetch = plex_fetch
        self.path_map_fn: Callable[[], list[dict[str, str]]] | None = None  # set by the app: the user's prefix map
        self._lock = threading.Lock()
        self._index = PlexIndex()
        self._nfo_cache: dict[str, tuple[float, str | None]] = {}
        self.last_error: str | None = None
        self._load()

    # -- plex
    def _plex_fetch(self) -> PlexFetch | None:
        if self._fetch is not None:
            return self._fetch
        url, token = plex.plex_config()
        return default_plex_fetch(url, token) if url and token else None

    def plex_available(self) -> bool:
        return self._plex_fetch() is not None

    def _load(self) -> None:
        if not self.cache_path or not self.cache_path.exists():
            return
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            self._index = PlexIndex(data.get("plex"), self._map())
        except Exception:
            pass

    def _map(self) -> list[dict[str, str]]:
        try:
            return self.path_map_fn() if self.path_map_fn else []
        except Exception:
            return []

    def reload_paths(self) -> None:
        """The user changed the Plex-to-app path prefix map: rebuild the matcher from the cached data."""
        with self._lock:
            self._index = PlexIndex(self._index.data, self._map())
            self._nfo_cache.clear()

    def _save(self) -> None:
        if not self.cache_path:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"version": 1, "plex": self._index.data}), encoding="utf-8")
            os.replace(tmp, self.cache_path)
        except OSError:
            pass

    def refresh_plex(self, force: bool = False) -> dict[str, Any]:
        fetch = self._plex_fetch()
        if fetch is None:
            return {"ok": False, "skipped": True, "reason": "Plex is not connected"}
        if not force and self._index and time.time() - self._index.fetched_at < self.PLEX_TTL:
            return {"ok": True, "cached": True, "files": len(self._index.data["files"])}
        try:
            idx = PlexIndex(fetch_plex_index(fetch), self._map())
        except Exception as exc:  # never leak the token: only the exception type and message
            self.last_error = f"{type(exc).__name__}: {exc}"
            token = plex.plex_config()[1]
            if token:
                self.last_error = self.last_error.replace(token, "***")
            return {"ok": False, "error": self.last_error}
        with self._lock:
            self._index = idx
            self.last_error = None
            self._nfo_cache.clear()
        self._save()
        return {"ok": True, "files": len(idx.data["files"]), "shows": len(idx.data["shows"])}

    def plex_age(self) -> float | None:
        return (time.time() - self._index.fetched_at) if self._index.fetched_at else None

    # -- lookup
    def lookup(self, video: Path) -> RatingInfo:
        kind = guess_kind(video)
        with self._lock:
            index = self._index
        raw, pkind = index.match(video) if index else (None, None)
        if pkind:
            kind = pkind
        if raw is not None or pkind:
            label = parse_rating(raw)
            if label:
                return RatingInfo(label, raw, "plex", kind)
        nfo = self._nfo(video)
        if nfo:
            return RatingInfo(nfo, nfo, "nfo", kind)
        # known to Plex but with a rating we cannot interpret (other country, empty): keep the raw text
        return RatingInfo(None, raw, "plex" if (pkind and raw) else None, kind)

    def _nfo(self, video: Path) -> str | None:
        key = str(video)
        try:
            mt = max((p.stat().st_mtime for p in nfo_candidates(video) if p.exists()), default=0.0)
        except OSError:
            mt = 0.0
        hit = self._nfo_cache.get(key)
        if hit and hit[0] == mt:
            return hit[1]
        val = rating_from_nfo(video) if mt else None
        self._nfo_cache[key] = (mt, val)
        return val


def matches_filter(info: dict[str, Any] | None, flt: str) -> bool:
    """Library filter: 'unknown', an exact label ('R'), or 'min:<label>' (at or above)."""
    rating = (info or {}).get("rating")
    flt = (flt or "").strip()
    if not flt or flt == "all":
        return True
    if flt == "unknown":
        return rating is None
    if flt.startswith("min:"):
        res = meets_threshold(rating, flt[4:])
        return bool(res)
    return rating == flt
