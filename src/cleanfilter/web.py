"""FastAPI web UI and API for cleanfilter."""
from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

from . import __version__, autoanalyze, devices, encoders, llm, media, muteplan, outsettings, plex, plexauth, ratings as ratings_mod, review, subclean, subclock, verify as verify_mod
from .cli import VIDEO_EXTS, config_dir, whisper_status, wordlist_path
from .jobs import CannotCancel, JobQueue
from . import loudness as loud_mod
from . import render as render_mod
from . import subtitles as subs_mod
from .render import edition_output_path
from .segments import read_json

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _parse_library_paths(raw: str | None) -> list[Path]:
    if raw:
        sep = "," if "," in raw else os.pathsep
        parts = [p.strip() for p in raw.split(sep) if p.strip()]
        return [Path(p) for p in parts]
    for candidate in ("/data", "/movies"):
        if Path(candidate).is_dir():
            return [Path(candidate)]
    return [Path.cwd()]


@dataclass
class WebSettings:
    libraries: list[Path] = field(default_factory=lambda: _parse_library_paths(
        os.environ.get("CLEANFILTER_LIBRARIES") or os.environ.get("CLEANFILTER_LIBRARY")
    ))
    review_dir: Path | None = field(default_factory=lambda: (
        Path(os.environ["CLEANFILTER_REVIEW_DIR"]) if os.environ.get("CLEANFILTER_REVIEW_DIR") else None
    ))
    work_dir: Path | None = field(default_factory=lambda: (
        Path(os.environ["CLEANFILTER_WORK_DIR"]) if os.environ.get("CLEANFILTER_WORK_DIR") else None
    ))
    output_mode: str = field(default_factory=lambda: (
        (os.environ.get("CLEANFILTER_OUTPUT_MODE")
         or ("clean-library" if os.environ.get("CLEANFILTER_CLEAN_LIBRARY") else "same-folder")).strip().lower()
    ))
    output_dir: Path | None = field(default_factory=lambda: (
        Path(os.environ["CLEANFILTER_OUTPUT_DIR"]) if os.environ.get("CLEANFILTER_OUTPUT_DIR") else None
    ))
    # a separate library root for clean editions (mode "clean-library"): Title (Year)/Title (Year).mkv inside it
    clean_library: Path | None = field(default_factory=lambda: (
        Path(os.environ["CLEANFILTER_CLEAN_LIBRARY"]) if os.environ.get("CLEANFILTER_CLEAN_LIBRARY") else None
    ))
    edition: str = field(default_factory=lambda: os.environ.get("CLEANFILTER_EDITION") or "Clean")
    whisper_model: str = field(default_factory=lambda: os.environ.get("CLEANFILTER_WHISPER_MODEL") or "small")
    preview_dir: Path = field(default_factory=lambda: Path(tempfile.gettempdir()) / "cleanfilter-previews")

    def review_path(self, video: Path) -> Path:
        """The film's review file (see review.find_review): the one place the web app gets it from."""
        return review.find_review(video, self.review_dir, self.work_dir)

    def target_path(self, video: Path, override_mode: str | None = None, ext: str = ".mkv") -> tuple[Path, Path | None]:
        """(expected output file, --out-dir for the render or None) for the given output mode."""
        mode = (override_mode or self.output_mode or "same-folder").strip().lower()
        if mode == "clean-library":
            if not self.clean_library:
                raise ValueError("no clean library folder is chosen (Settings, 'Clean copies')")
            return render_mod.clean_library_path(video, self.libraries, self.clean_library, ext), None
        d = self.effective_output_dir(mode)
        return edition_output_path(video, self.edition, d, ext), d

    def effective_output_dir(self, override_mode: str | None = None) -> Path | None:
        mode = (override_mode or self.output_mode or "same-folder").strip().lower()
        if mode == "separate-dir":
            return self.output_dir or (config_dir() / "output")
        return None


# ------------------------------------------------------------------ Browser playback helpers
# Containers/codecs that mainstream browsers (Chrome, Firefox, Safari, Edge) play natively.
CLIP_PREROLL = 12.0  # seconds decoded before a preview clip and trimmed off (open-GOP safe)

_BROWSER_CONTAINERS = {
    ".mp4": {"video": {"h264", "av1", "vp9"}, "audio": {"aac", "mp3", "opus", "flac", None}},
    ".m4v": {"video": {"h264"}, "audio": {"aac", "mp3", None}},
    ".webm": {"video": {"vp8", "vp9", "av1"}, "audio": {"opus", "vorbis", None}},
}
_STATIC_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+\.(js|css|png|svg|ico)$")
_STATIC_TYPES = {
    "js": "text/javascript", "css": "text/css", "png": "image/png",
    "svg": "image/svg+xml", "ico": "image/x-icon",
}
_BOX_COLORS = {  # BGR
    "EXPOSED": (60, 60, 239),
    "COVERED": (13, 160, 229),
}


def _probe_streams(path: Path) -> dict[str, Any]:
    try:
        res = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "stream=codec_type,codec_name:format=duration,format_name", "-of", "json", str(path)],
            capture_output=True, text=True, timeout=60,
        )
        data = json.loads(res.stdout or "{}")
    except Exception:
        data = {}
    video = audio = None
    for st in data.get("streams", []):
        if st.get("codec_type") == "video" and video is None:
            video = st.get("codec_name")
        elif st.get("codec_type") == "audio" and audio is None:
            audio = st.get("codec_name")
    try:
        duration = float(data.get("format", {}).get("duration") or 0.0)
    except (TypeError, ValueError):
        duration = 0.0
    return {"video_codec": video, "audio_codec": audio, "duration": duration}


def _browser_playable(path: Path, probe: dict[str, Any]) -> tuple[bool, str]:
    rules = _BROWSER_CONTAINERS.get(path.suffix.lower())
    if not rules:
        return False, f"{path.suffix.lower() or 'this'} container is not supported by browsers"
    if probe.get("video_codec") not in rules["video"]:
        return False, f"video codec {probe.get('video_codec') or 'unknown'} is not supported by browsers"
    if probe.get("audio_codec") not in rules["audio"]:
        return False, f"audio codec {probe.get('audio_codec')} is not supported by browsers"
    return True, "playable"


def _draw_boxes(img_path: Path, boxes: list[list[Any]]) -> None:
    """Draw normalised [x1, y1, x2, y2, class, score] boxes onto a JPEG in place (OpenCV, optional)."""
    try:
        import cv2
    except Exception:
        return
    img = cv2.imread(str(img_path))
    if img is None:
        return
    h, w = img.shape[:2]
    thick = max(2, w // 160)
    for b in boxes:
        try:
            x1, y1, x2, y2 = (float(v) for v in b[:4])
        except (TypeError, ValueError):
            continue
        cls = str(b[4]) if len(b) > 4 else ""
        score = b[5] if len(b) > 5 else None
        color = (168, 85, 247)
        for key, col in _BOX_COLORS.items():
            if key in cls:
                color = col
        px1, py1 = int(max(0.0, min(1.0, x1)) * w), int(max(0.0, min(1.0, y1)) * h)
        px2, py2 = int(max(0.0, min(1.0, x2)) * w), int(max(0.0, min(1.0, y2)) * h)
        cv2.rectangle(img, (px1, py1), (px2, py2), color, thick)
        label = cls.replace("_", " ").title()
        if isinstance(score, (int, float)):
            label += f" {float(score):.2f}"
        if label.strip():
            fs = max(0.35, w / 800)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
            ly = py1 - 4 if py1 - th - 6 > 0 else py1 + th + 6
            cv2.rectangle(img, (px1, ly - th - 4), (px1 + tw + 6, ly + 3), color, -1)
            cv2.putText(img, label, (px1 + 3, ly), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(img_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])


def _video_id(path: Path) -> str:
    return hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest()[:16]


def _segment_counts(doc: dict[str, Any]) -> dict[str, int]:
    counts = {"total": 0, "mute": 0, "cut": 0, "blur": 0, "keep": 0}
    for s in doc.get("segments", []):
        counts["total"] += 1
        a = s.get("action")
        if a in counts:
            counts[a] += 1
    return counts


class LibraryIndex:
    def __init__(self, settings: WebSettings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._by_id: dict[str, dict[str, Any]] = {}
        self._ordered_ids: list[str] = []
        self._libraries: list[str] = []
        self._last_scan: float = 0.0
        self.rating_lookup: Any = None  # set by create_app: path -> ratings.RatingInfo (cache only)

    def _is_excluded(self, p: Path, root: Path | None = None) -> bool:
        # hidden files/folders inside the library only; the library root itself may live under a dot-dir
        parts = p.parts
        if root is not None:
            try:
                parts = p.relative_to(root).parts
            except ValueError:
                pass
        if any(part.startswith(".") for part in parts):
            return True
        if "{edition-" in p.name.lower():
            return True
        for out_dir in (self.settings.output_dir, self.settings.clean_library):
            if out_dir:
                try:
                    p.resolve().relative_to(out_dir.resolve())
                    return True      # clean editions are never listed as source films
                except ValueError:
                    pass
        return False

    def scan(self) -> None:
        by_id: dict[str, dict[str, Any]] = {}
        ordered: list[str] = []
        lib_names: set[str] = set()

        roots = [r for r in self.settings.libraries if r.exists() and r.is_dir()]
        single_root = len(roots) == 1

        for root in roots:
            root_resolved = root.resolve()
            root_label = root.name or str(root)
            for p in sorted(root_resolved.rglob("*")):
                if not p.is_file() or p.suffix.lower() not in VIDEO_EXTS:
                    continue
                if self._is_excluded(p, root_resolved):
                    continue
                rel = p.relative_to(root_resolved)
                if single_root and len(rel.parts) > 1:
                    lib = rel.parts[0]
                else:
                    lib = root_label
                lib_names.add(lib)
                vid = _video_id(p)
                if vid in by_id:
                    continue
                st = p.stat()
                by_id[vid] = {
                    "id": vid,
                    "path": p,
                    "name": p.stem,
                    "filename": p.name,
                    "rel_path": str(rel),
                    "library": lib,
                    "size": st.st_size,
                    "mtime": int(st.st_mtime),
                }
                ordered.append(vid)

        with self._lock:
            self._by_id = by_id
            self._ordered_ids = ordered
            self._libraries = sorted(lib_names)
            self._last_scan = time.time()

    def ensure_scanned(self, max_age: float = 30.0) -> None:
        if time.time() - self._last_scan > max_age or not self._ordered_ids:
            self.scan()

    def get(self, video_id: str) -> dict[str, Any] | None:
        self.ensure_scanned(max_age=300.0)
        with self._lock:
            item = self._by_id.get(video_id)
            return dict(item) if item else None

    def all_items(self) -> list[dict[str, Any]]:
        self.ensure_scanned()
        with self._lock:
            return [dict(self._by_id[vid]) for vid in self._ordered_ids if vid in self._by_id]

    def enrich(self, item: dict[str, Any], jobs: JobQueue) -> dict[str, Any]:
        video: Path = item["path"]
        rp = self.settings.review_path(video)
        review_status = "none"
        seg_counts = None
        duration = None
        approved_at = None
        if rp.exists():
            try:
                doc = read_json(rp)
                review_status = doc.get("status", "pending_review")
                seg_counts = _segment_counts(doc)
                duration = doc.get("video", {}).get("duration")
                approved_at = doc.get("approved_at")
            except Exception:
                review_status = "error"

        lib_clean = (render_mod.clean_library_path(video, self.settings.libraries, self.settings.clean_library)
                     if self.settings.clean_library else None)
        same_clean = edition_output_path(video, self.settings.edition, None)
        sep_dir = self.settings.effective_output_dir("separate-dir")
        sep_clean = edition_output_path(video, self.settings.edition, sep_dir) if sep_dir else None
        clean_path = None
        if same_clean.exists():
            clean_path = str(same_clean)
        elif sep_clean and sep_clean.exists():
            clean_path = str(sep_clean)
        elif lib_clean and lib_clean.exists():
            clean_path = str(lib_clean)

        return {
            "id": item["id"],
            "name": item["name"],
            "filename": item["filename"],
            "rel_path": item["rel_path"],
            "library": item["library"],
            "size": item["size"],
            "mtime": item["mtime"],
            "duration": duration,
            "review_status": review_status,
            "review_path": str(rp) if rp.exists() else None,
            "segment_counts": seg_counts,
            "approved_at": approved_at,
            "has_clean_edition": clean_path is not None,
            "clean_edition_path": clean_path,
            "active_job": jobs.active_for_video(item["id"]),
            "rating": self._rating_fields(video),
        }

    def _rating_fields(self, video: Path) -> dict[str, Any] | None:
        if self.rating_lookup is None:
            return None
        return self.rating_lookup(video).to_dict()

    def list_items(
        self,
        jobs: JobQueue,
        *,
        q: str = "",
        library: str = "",
        status: str = "all",
        rating: str = "",
    ) -> dict[str, Any]:
        self.ensure_scanned()
        with self._lock:
            items = [dict(self._by_id[vid]) for vid in self._ordered_ids if vid in self._by_id]
            libs = list(self._libraries)

        ql = q.strip().lower()
        out = []
        for it in items:
            if library and it["library"] != library:
                continue
            if ql and ql not in it["name"].lower() and ql not in it["rel_path"].lower():
                continue
            enriched = self.enrich(it, jobs)
            if rating and not ratings_mod.matches_filter(enriched.get("rating"), rating):
                continue
            if status == "has_clean" and not enriched["has_clean_edition"]:
                continue
            elif status in ("none", "pending_review", "approved") and enriched["review_status"] != status:
                continue
            out.append(enriched)

        return {"libraries": libs, "total": len(out), "items": out}


# ------------------------------------------------------------------ Request models
class AnalyzeRequest(BaseModel):
    video_id: str
    source: str = "whisper"
    model: str | None = None
    backend: str | None = None  # auto | whispercpp | faster-whisper
    tiers: str = "default"
    no_profanity: bool = False
    no_nudity: bool = False
    scenes: bool = True  # scene-level sex-scene detection
    crude: bool = True  # crude-line filter: lines sexual or crude by meaning
    thorough: bool | None = None  # also transcribe the centre channel (None = automatic: on with a GPU)
    transcribe_again: bool = False  # ignore the saved transcript of an earlier analysis
    fps: float = 2.0
    threshold: float = 0.45
    policy: str = "auto"
    overwrite: bool = True


class RenderRequest(BaseModel):
    video_id: str
    bleep: bool = False
    encoder: str = "auto"
    codec: str = "auto"
    blur_method: str = "gaussian"
    verify: bool = True  # listen to the clean audio afterwards and report words still recognisable
    verify_fix: bool = True  # repair the review first (widen / add mutes); False = only report after the render
    mute_mode: str | None = None  # None = the film's setting (review), else "all" / "centre"
    output_mode: str | None = None  # "same-folder" | "separate-dir" | "clean-library"
    keep_other_audio: bool = False  # keep soundtrack tracks in other languages (default: main track + aligned same-language tracks)
    picture: str | None = None  # original | 1080p-sdr | 4k-sdr | 4k-hdr (None = the server default)
    sound: str | None = None  # original | 5.1 | stereo | both (None = the server default)
    loudness: str | None = None  # off | clearer | night (None = the server default)
    cuts: str | None = None  # blank | splice: what a cut without its own setting does
    full_encode: bool = False  # encode the picture again even when only mutes or subtitles changed
    overwrite: bool = True
    plex_scan: bool = True


class SegmentModel(BaseModel):
    # detector-specific fields (confirmed, confirm, ...) must survive a save from the UI
    model_config = ConfigDict(extra="allow")

    id: str | None = None
    start: float = Field(ge=0.0)
    end: float = Field(gt=0.0)
    action: str
    suggested_action: str | None = None
    category: str = "manual"
    confidence: float = 1.0
    reason: str = ""
    label: str | None = None
    tier: str | None = None
    samples: list[dict[str, Any]] | None = None
    reviewed: bool = False


class SubtitleOptions(BaseModel):
    # how muted words look in the clean edition's subtitles; None = the global default
    style: str | None = None


class AudioOptions(BaseModel):
    # how the clean edition silences a muted word: "all" channels, or "centre" (surround tracks:
    # the dialogue channel, plus the other channels only where they carry the word); None = default
    mute_mode: str | None = None


class ReviewUpdateRequest(BaseModel):
    segments: list[SegmentModel]
    subtitles: SubtitleOptions | None = None  # omitted = leave the film's setting unchanged
    audio: AudioOptions | None = None  # omitted = leave the film's setting unchanged
    repair_seen: int | None = None  # the last mute repair the page knows of (review "repairs"); later ones are kept


class SubtitlePreviewRequest(BaseModel):
    segments: list[SegmentModel] | None = None  # the review as it stands in the editor; omitted = the saved review
    style: str | None = None


class VerifyRequest(BaseModel):
    video_id: str
    fix: bool = False  # widen / add mutes in the review file (the review screen leaves this to the user)


class ApproveRequest(BaseModel):
    by: str = "web-ui"


class SummaryRequest(BaseModel):
    segment_id: str | None = None
    start: float = Field(ge=0.0)
    end: float = Field(gt=0.0)


# Auto-analysis settings (see the separate block in create_app)
class AutoSettingsPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool | None = None
    movie_threshold: str | None = None
    tv_threshold: str | None = None
    unknown_policy: str | None = None
    libraries: list[str] | None = None
    options: dict[str, Any] | None = None
    quiet_enabled: bool | None = None
    quiet_start: str | None = None
    quiet_end: str | None = None
    allow_during_user_job: bool | None = None

class QueueExistingRequest(BaseModel):
    confirm: bool = False
    expected_count: int | None = None


class PlexChooseRequest(BaseModel):
    model_config = {"extra": "forbid"}
    server_id: str
    connection_index: int | None = None
    url: str | None = None


class PlexPathsRequest(BaseModel):
    model_config = {"extra": "forbid"}
    map: list[dict[str, str]]


# ------------------------------------------------------------------ App factory
class LLMRequest(BaseModel):
    # Any, all optional: a validation error would echo the body, key included
    url: Any = None
    model: Any = None
    key: Any = None


class CrudeTryRequest(BaseModel):
    # the whole message the language model gets before the lines; omitted = what an analysis sends
    system: str | None = Field(default=None, max_length=20000)


class OutputRequest(BaseModel):
    output_mode: str | None = None
    clean_library: str | None = None
    picture: str | None = None
    sound: str | None = None
    loudness: str | None = None
    cuts: str | None = None


class FolderRequest(BaseModel):
    parent: str
    name: str


def create_app(settings: WebSettings | None = None) -> FastAPI:
    cfg = settings or WebSettings()
    out_saved = outsettings.load(config_dir())  # chosen in the Settings tab: wins over the environment

    def _apply_output() -> None:
        cfg.output_mode = out_saved.get("output_mode", cfg.output_mode)
        if out_saved.get("clean_library"):
            cfg.clean_library = Path(out_saved["clean_library"])

    def _render_defaults() -> dict[str, str]:
        return {"picture": out_saved.get("picture") or render_mod.default_picture(),
                "sound": out_saved.get("sound") or render_mod.default_sound(),
                "loudness": out_saved.get("loudness") or loud_mod.default_loudness(),
                "cuts": out_saved.get("cuts") or (os.environ.get("CLEANFILTER_CUTS") or "blank").strip().lower()}

    _apply_output()
    cfg.preview_dir.mkdir(parents=True, exist_ok=True)
    index = LibraryIndex(cfg)
    index.scan()
    jobs = JobQueue(on_complete=lambda _job: index.scan(), times_path=config_dir() / "job-times.json")

    info_cache: dict[str, Any] = {}
    info_lock = threading.Lock()
    clip_lock = threading.Lock()
    clip_audio: dict = {}

    app = FastAPI(title="House Cut", version=__version__)

    def _get_info() -> dict[str, Any]:
        with info_lock:
            if not info_cache:
                encs = {
                    e: encoders.works(e)
                    for e in ("h264_nvenc", "hevc_nvenc", "h264_qsv", "hevc_qsv", "h264_vaapi", "hevc_vaapi")
                }
                chosen = encoders.choose("h264", "auto")
                info_cache.update({
                    "version": __version__,
                    "devices": devices.summary(),
                    "encoders": encs,
                    "auto_encoder_h264": chosen["encoder"],
                })
        return {
            **info_cache,
            "config_dir": str(config_dir()),
            "wordlist": wordlist_path(None),
            "libraries": [str(p) for p in cfg.libraries],
            "output_mode": cfg.output_mode,
            "output_dir": str(cfg.effective_output_dir("separate-dir")) if cfg.output_dir else None,
            "clean_library": str(cfg.clean_library) if cfg.clean_library else None,
            "edition": cfg.edition,
            "whisper_model": cfg.whisper_model,
            "whisper": whisper_status(),
            "whisper_backend_default": os.environ.get("CLEANFILTER_WHISPER_BACKEND") or "auto",
            "plex_configured": plex.is_configured(),
            "summary_model": _summary_status(),
            "subtitle_styles": list(subclean.STYLES),
            "subtitle_style_default": subclean.default_style(),
            **{f"{k}_default": v for k, v in _render_defaults().items()},
        }

    # ---- bridge-card summaries (local model; weights downloaded on first use in the background)
    summary_lock = threading.Lock()
    dialogue_cache: dict[str, tuple[float, list, str]] = {}
    dl_state: dict[str, Any] = {"thread": None, "error": None}

    def _summary_status() -> dict[str, Any]:
        from . import summary
        st = summary.status()
        th = dl_state.get("thread")
        st["downloading"] = bool(th and th.is_alive())
        st["download_error"] = dl_state.get("error")
        if st["downloading"]:
            d = Path(st["path"])
            got = sum(f.stat().st_size for f in d.glob("*") if f.is_file()) if d.is_dir() else 0
            st["download_pct"] = min(99, int(got * 100 / max(1, st["size_mb"] * 1_000_000)))
        return st

    def _start_summary_download() -> None:
        from . import summary
        th = dl_state.get("thread")
        if th and th.is_alive():
            return

        def run() -> None:
            dl_state["error"] = None
            try:
                summary.ensure_model()
            except Exception as e:  # offline, disk full, checksum
                dl_state["error"] = str(e)
        dl_state["thread"] = threading.Thread(target=run, name="summary-download", daemon=True)
        dl_state["thread"].start()

    def _require_video(video_id: str) -> dict[str, Any]:
        item = index.get(video_id)
        if not item or not item["path"].exists():
            raise HTTPException(status_code=404, detail="Video not found in mounted libraries")
        return item

    @app.get("/", response_class=HTMLResponse)
    def root() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        if not html_path.exists():
            raise HTTPException(status_code=500, detail="UI static/index.html missing")
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/info")
    def api_info() -> dict[str, Any]:
        return _get_info()

    @app.get("/api/library")
    def api_library(
        q: str = Query(default=""),
        library: str = Query(default=""),
        status: str = Query(default="all"),
        rating: str = Query(default=""),
    ) -> dict[str, Any]:
        return index.list_items(jobs, q=q, library=library, status=status, rating=rating)

    @app.post("/api/library/refresh")
    def api_library_refresh() -> dict[str, Any]:
        index.scan()
        return index.list_items(jobs)

    @app.get("/api/review/{video_id}")
    def api_get_review(video_id: str) -> dict[str, Any]:
        item = _require_video(video_id)
        enriched = index.enrich(item, jobs)
        rp = cfg.review_path(item["path"])
        if not rp.exists():
            return {"video": enriched, "review": None}
        doc = read_json(rp)
        return {"video": enriched, "review": doc}

    @app.put("/api/review/{video_id}")
    def api_put_review(video_id: str, body: ReviewUpdateRequest) -> dict[str, Any]:
        item = _require_video(video_id)
        rp = cfg.review_path(item["path"])
        if not rp.exists():
            # Allow creating a manual review file even before analyze
            doc = review.build(item["path"], None, None, {"manual": True})
        else:
            doc = read_json(rp)

        used_ids: set[str] = set()
        next_num = 1
        new_segs: list[dict[str, Any]] = []
        for s in sorted(body.segments, key=lambda x: (x.start, x.end)):
            if s.action not in review.ACTIONS:
                raise HTTPException(status_code=400, detail=f"Invalid action: {s.action!r}")
            if s.end <= s.start:
                raise HTTPException(status_code=400, detail=f"Segment end ({s.end}) must be > start ({s.start})")
            sid = s.id if (s.id and s.id not in used_ids) else None
            while not sid:
                cand = f"s{next_num:04d}"
                next_num += 1
                if cand not in used_ids:
                    sid = cand
            used_ids.add(sid)
            seg_dict: dict[str, Any] = {
                "id": sid,
                "start": round(float(s.start), 3),
                "end": round(float(s.end), 3),
                "action": s.action,
                "suggested_action": s.suggested_action or s.action,
                "category": s.category or "manual",
                "confidence": round(float(s.confidence), 3),
                "reason": s.reason or "",
                "reviewed": bool(s.reviewed),
            }
            if s.label is not None:
                seg_dict["label"] = s.label
            if s.tier is not None:
                seg_dict["tier"] = s.tier
            if s.samples is not None:
                seg_dict["samples"] = s.samples
            for k, v in (s.model_extra or {}).items():
                seg_dict.setdefault(k, v)
            new_segs.append(seg_dict)

        verify_mod.keep_repairs(doc, new_segs, body.repair_seen)
        muteplan.keep_newer(doc.get("segments") or [], new_segs)
        changed = muteplan.without(doc.get("segments") or []) != muteplan.without(new_segs)
        doc["segments"] = new_segs
        if body.subtitles is not None:
            style = (body.subtitles.style or "").strip().lower() or None
            if style is not None and style not in subclean.STYLES:
                raise HTTPException(status_code=400, detail=f"Invalid subtitle style: {style!r}")
            before = (doc.get("subtitles") or {}).get("style")
            if style is None:
                doc.pop("subtitles", None)
            else:
                doc["subtitles"] = {"style": style}
            changed = changed or before != style
        if body.audio is not None:
            mode = (body.audio.mute_mode or "").strip().lower() or None
            if mode not in (None, "all", "centre"):
                raise HTTPException(status_code=400, detail=f"Invalid mute mode: {mode!r}")
            before = (doc.get("audio") or {}).get("mute_mode")
            if mode is None:
                doc.pop("audio", None)
            else:
                doc["audio"] = {"mute_mode": mode}
            changed = changed or before != mode
        if changed and doc.get("status") == "approved":
            doc["status"] = "pending_review"
            doc["approved_at"] = None
            doc["approved_by"] = None

        errs = review.validate(doc)
        if errs:
            raise HTTPException(status_code=400, detail="; ".join(errs))

        rp.parent.mkdir(parents=True, exist_ok=True)
        review.save(rp, doc)
        return {"video": index.enrich(item, jobs), "review": doc}

    @app.get("/api/summary/status")
    def api_summary_status() -> dict[str, Any]:
        return _summary_status()

    @app.post("/api/review/{video_id}/summary")
    def api_write_summary(video_id: str, body: SummaryRequest) -> dict[str, Any]:
        """Card text for a cut from the dialogue inside it. Does not change the review file: the
        UI puts the text in the segment's card_text and saves as usual."""
        from . import summary
        from .cutplan import FALLBACK_TEXT
        from .wordlist import DEFAULT_TIERS, WordList
        item = _require_video(video_id)
        if body.end <= body.start:
            raise HTTPException(status_code=400, detail="end must be after start")
        st = _summary_status()
        base = {"text": "", "source": "fallback", "fallback": FALLBACK_TEXT, "segment_id": body.segment_id}
        if not st["installed"]:
            if not st["download_enabled"]:
                return base | {"reason": f"The summary model ({st['model']}) is not installed and downloads are off."}
            if st.get("download_error") and not st["downloading"]:
                err = st["download_error"]
                dl_state["error"] = None  # next click retries
                return base | {"reason": f"Could not download the summary model: {err}"}
            _start_summary_download()
            st = _summary_status()
            return base | {"downloading": True, "download_pct": st.get("download_pct", 0),
                           "reason": f"Downloading the summary model ({st['model']}, about {st['size_mb'] // 1000 + 1} GB) "
                                     f"on first use: {st.get('download_pct', 0)}%. Try again when it is done."}
        video: Path = item["path"]
        rp = cfg.review_path(video)
        doc = read_json(rp) if rp.exists() else None
        key = str(video)
        mtime = video.stat().st_mtime
        cached = dialogue_cache.get(key)
        if not cached or cached[0] != mtime:
            cues, src = summary.dialogue_cues(video, doc)
            cached = (mtime, cues, src)
            if cues:  # do not cache "no dialogue": subtitles may be added later
                dialogue_cache[key] = cached
        _, cues, src = cached
        wl = WordList.load(wordlist_path(None), DEFAULT_TIERS)
        with summary_lock:
            res = summary.summarize(cues, body.start, body.end, video.name, wl)
        out = base | {k: res.get(k) for k in ("text", "source", "reason", "model", "dialogue_lines")}
        out["dialogue_source"] = src
        if res.get("stats"):
            out["seconds"] = res["stats"].get("total_s")
        return out

    subtitle_cache: dict[tuple[str, int], tuple[list[dict], list[dict]]] = {}

    @app.post("/api/media/{video_id}/subtitles/clean")
    def api_media_clean_subtitles(video_id: str, body: SubtitlePreviewRequest | None = None) -> dict[str, Any]:
        """The subtitle cues that will be written for the clean edition, on the original film timeline.

        Same code path as the render: the film's text subtitle track in the analysed language is cleaned by
        subclean with the film's subtitle style and the keep / mute choices (`segments` when the editor sends
        its current, maybe unsaved, state), before any cut retiming. Each cue has `text` (clean) and `orig`."""
        from .wordlist import WordList, DEFAULT_TIERS
        item = _require_video(video_id)
        p: Path = item["path"]
        rp = cfg.review_path(p)
        doc = read_json(rp) if rp.exists() else None
        key = (video_id, int(item["mtime"]))
        if key not in subtitle_cache:
            try:
                subtitle_cache[key] = subs_mod.collect_sources(p)
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"Could not read the subtitles: {exc}")
        sources, skipped = subtitle_cache[key]
        if not sources:
            return {"available": False, "reason": "no text subtitle track in the file or next to it",
                    "skipped": skipped, "cues": []}
        want = subclean.style_for(doc, body.style if body else None)
        if body and body.style and body.style.strip().lower() not in subclean.STYLES:
            raise HTTPException(status_code=400, detail=f"Invalid subtitle style: {body.style!r}")
        lang = media.lang_code(((doc or {}).get("analysis") or {}).get("language")) or "en"

        def rank(src: dict) -> tuple:
            return (not src.get("forced"), media.lang_code(src.get("language")) == lang,
                    media.lang_code(src.get("language")) in (None, lang), len(src["cues"]))
        best = max(sources, key=rank)
        best = dict(best, cues=subclock.shift_cues(best["cues"], (doc or {}).get("transcript"))[0])
        segs = [s.model_dump() for s in body.segments] if body and body.segments is not None \
            else ((doc or {}).get("segments") or [])
        tiers = (((doc or {}).get("analysis") or {}).get("tiers") or DEFAULT_TIERS)
        try:
            wl = WordList.load(wordlist_path(None), tiers)
        except (OSError, SystemExit):
            wl = None
        smap = subclean.SubstitutionMap.load(None) if want in ("clean", "playful") else None
        cleaner = subclean.Cleaner(segs, wl, want, smap)
        cleaner.match_lines(best["cues"])
        stats = {"masked_words": 0, "kept_words": 0, "unmatched_masked": 0, "sentences_replaced": 0,
                 "cues_removed": 0, "style": want}
        out = []
        for c in best["cues"]:       # cue by cue (what Cleaner.clean does), so each keeps its source text
            d = cleaner.clean_cue(dict(c), stats)
            out.append({"start": round(float(c["start"]), 3), "end": round(float(c["end"]), 3),
                        "text": d["text"] if d is not None else "", "orig": c["text"]})
        return {"available": True, "style": want, "origin": best["origin"], "language": best.get("language"),
                "title": best.get("title"), "cues": out, "stats": stats,
                "tracks": [{"origin": x["origin"], "language": x.get("language"), "cues": len(x["cues"]),
                            "forced": bool(x.get("forced"))} for x in sources]}

    @app.get("/api/subtitles/preview")
    def api_subtitle_preview(text: str = Query(..., max_length=200), style: str | None = None) -> dict[str, Any]:
        """What a muted word/phrase looks like in the clean subtitles with the given style."""
        from .wordlist import WordList
        st = (style or subclean.default_style()).strip().lower()
        if st not in subclean.STYLES:
            raise HTTPException(status_code=400, detail=f"Invalid subtitle style: {st!r}")
        try:
            wl = WordList.load(wordlist_path(None), ["all"])
        except (OSError, SystemExit):
            wl = None
        seg = {"start": 0.0, "end": 1.0, "action": "mute", "category": "profanity", "label": text}
        cues, _ = subclean.clean_cues([{"start": 0.0, "end": 1.0, "text": text}], [seg], wl, st)
        return {"style": st, "input": text, "text": cues[0]["text"] if cues else ""}

    @app.post("/api/review/{video_id}/segments/{seg_id}/split")
    def api_split_segment(video_id: str, seg_id: str) -> dict[str, Any]:
        """Split a joined language segment (a run of dense swearing) back into its individual words."""
        item = _require_video(video_id)
        rp = cfg.review_path(item["path"])
        if not rp.exists():
            raise HTTPException(status_code=404, detail="No review file")
        doc = read_json(rp)
        try:
            new = review.split_run(doc, seg_id)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"No segment {seg_id}")
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        if doc.get("status") == "approved":
            doc["status"], doc["approved_at"], doc["approved_by"] = "pending_review", None, None
        review.save(rp, doc)
        return {"video": index.enrich(item, jobs), "review": doc, "new": [s["id"] for s in new]}

    _clean_sub_cache: dict = {}

    @app.get("/api/review/{video_id}/subtitles/clean")
    def api_clean_subtitles(video_id: str, style: str | None = None) -> dict[str, Any]:
        """The clean subtitles as the render will write them, on the ORIGINAL timeline (no cuts
        applied): "cues" is the full clean track, "forced" the lines that long mutes (runs, whole-line
        mutes) silence, which the clean edition carries as a forced track. For the review player's
        subtitle overlay."""
        from . import subtitles as subs_mod
        from .wordlist import WordList
        item = _require_video(video_id)
        video = Path(item["path"])
        rp = cfg.review_path(video)
        doc = read_json(rp) if rp.exists() else None
        key = (str(video), video.stat().st_mtime if video.exists() else 0)
        if key not in _clean_sub_cache:  # reading embedded tracks scans the whole file: keep it
            _clean_sub_cache.clear()
            _clean_sub_cache[key] = subs_mod.collect_sources(video)
        srcs, skipped = _clean_sub_cache[key]
        srcs = [dict(x) for x in srcs]
        st = subclean.style_for(doc, style)
        tiers = ((doc or {}).get("analysis") or {}).get("tiers")
        try:
            wl = WordList.load(wordlist_path(None), tiers)
        except (OSError, SystemExit):
            wl = None
        out, _sk = subs_mod.process_sources(video, [], wl, True, segments=(doc or {}).get("segments", []),
                                            style=st, sources=(srcs, skipped),
                                            transcript=(doc or {}).get("transcript"))
        full = [x for x in out if not x.get("forced")]
        forced = [x for x in out if x.get("generated")]
        main = full[0] if full else None
        return {"style": st, "origin": main["origin"] if main else None,
                "cues": main["cues"] if main else [], "forced": forced[0]["cues"] if forced else [],
                "forced_min_mute_s": subs_mod.FORCED_MIN_MUTE}

    @app.post("/api/review/{video_id}/approve")
    def api_approve_review(video_id: str, body: ApproveRequest | None = None) -> dict[str, Any]:
        item = _require_video(video_id)
        rp = cfg.review_path(item["path"])
        if not rp.exists():
            raise HTTPException(status_code=404, detail="No review file found; run Analyze first")
        doc = read_json(rp)
        errs = review.validate(doc)
        if errs:
            raise HTTPException(status_code=400, detail="; ".join(errs))
        by = (body.by if body and body.by else "web-ui").strip()
        approved = review.approve(rp, by=by)
        return {"video": index.enrich(item, jobs), "review": approved}

    mute_plan_lock = threading.Lock()

    @app.post("/api/review/{video_id}/mute-plan")
    def api_mute_plan(video_id: str) -> dict[str, Any]:
        """What each mute of a review silences (every channel or the dialogue channel) and why. Reviews made
        before this was stored get it here from the loudness of each word; listening for the word in the
        other channels is left to the mute check and the render (`listened` false until then)."""
        item = _require_video(video_id)
        rp = cfg.review_path(item["path"])
        if not rp.exists():
            raise HTTPException(status_code=404, detail="No review file found; run Analyze first")
        with mute_plan_lock:
            doc = read_json(rp)
            try:
                new = muteplan.ensure(item["path"], doc, transcribe=False)
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"Could not read the soundtrack: {str(exc)[:200]}")
            muteplan.record(rp, doc, new)
        return {"mute_plan": doc.get("mute_plan"),
                "decisions": {s["id"]: s["mute_auto"] for s in doc["segments"] if s.get("mute_auto") and s.get("id")}}

    @app.get("/api/media/{video_id}/stream")
    def api_stream_media(video_id: str) -> FileResponse:
        """Serve original video with HTTP Range support (Starlette FileResponse)."""
        item = _require_video(video_id)
        p: Path = item["path"]
        mime, _ = mimetypes.guess_type(str(p))
        return FileResponse(p, media_type=mime or "application/octet-stream", filename=p.name)

    def review_mute_mode(p: Path) -> str:
        try:
            doc = read_json(cfg.review_path(p))
            m = str((doc.get("audio") or {}).get("mute_mode") or "")
            return m if m in ("all", "centre") else render_mod.DEFAULT_MUTE_MODE
        except Exception:
            return render_mod.DEFAULT_MUTE_MODE

    @app.get("/api/media/{video_id}/clip")
    def api_media_clip(
        video_id: str,
        start: float = Query(ge=0.0),
        end: float = Query(gt=0.0),
        pad: float = Query(default=3.0, ge=0.0, le=15.0),
        clean: bool = Query(default=False),
        mutes: str | None = Query(default=None, max_length=8000),
        mode: str | None = Query(default=None),
    ) -> FileResponse:
        """Generate (and cache) a short browser-playable H.264/AAC MP4 preview clip around a segment.

        clean=1 returns the same clip with its audio run through the renderer's mute graph: `mutes` lists
        the spans to silence ("start-end", comma separated, movie seconds, "-a" suffix = silence every
        channel) exactly as currently set in the review (unsaved changes included), `mode` is the film's
        mute mode (all | centre). The audio comes from the film's main track with its real channel layout
        and is downmixed to stereo; the video is copied from the cached original clip, so only the audio
        is re-encoded."""
        item = _require_video(video_id)
        p: Path = item["path"]
        clip_start = max(0.0, round(start - pad, 2))
        clip_dur = min(60.0, max(1.0, round((end + pad) - clip_start, 2)))

        # the first audio stream is not always the film's main soundtrack (it can be a dub)
        akey = (video_id, item["mtime"])
        if akey not in clip_audio:
            try:
                clip_audio[akey] = media.pick_audio_stream(p)
            except Exception:
                clip_audio[akey] = 0
        aidx = clip_audio[akey]
        pre = min(clip_start, CLIP_PREROLL)
        key = f"{video_id}_{item['mtime']}_a{aidx}_{clip_start:.2f}_{clip_dur:.2f}_v3.mp4"  # v3: pre-roll + HDR tone-map
        out = cfg.preview_dir / key
        headers = {"X-Clip-Start": f"{clip_start:.3f}", "X-Clip-Duration": f"{clip_dur:.3f}",
                   "X-Audio-Stream": str(aidx), "Cache-Control": "public, max-age=3600"}
        if not out.exists():
            with clip_lock:
                if not out.exists():
                    tmp = cfg.preview_dir / f".tmp_{os.getpid()}_{key}"
                    # HDR is tone-mapped so the clip is not washed out (frames.output_filter)
                    from . import frames as frames_mod
                    try:
                        clip_vf = ",".join(frames_mod.output_filter(frames_mod.probe(p), 960, True))
                    except Exception:
                        clip_vf = "scale='min(960,iw)':-2"
                    cmd = [
                        "ffmpeg", "-hide_banner", "-v", "error", "-y",
                        # decode from a little earlier and trim: a plain fast seek lands on a keyframe of
                        # an open GOP (.m2ts, HEVC remuxes) and leaves broken leading frames
                        "-ss", f"{clip_start - pre:.3f}",
                        "-i", str(p),
                        "-ss", f"{pre:.3f}",
                        "-t", f"{clip_dur:.3f}",
                        "-map", "0:v:0",
                        "-map", f"0:a:{aidx}?",
                        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
                        "-vf", clip_vf,
                        "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-b:a", "128k", "-ac", "2",
                        "-movflags", "+faststart",
                        str(tmp),
                    ]
                    res = subprocess.run(cmd, capture_output=True, text=True)
                    if res.returncode != 0 or not tmp.exists():
                        tmp.unlink(missing_ok=True)
                        raise HTTPException(
                            status_code=500,
                            detail=f"Preview clip failed: {(res.stderr or 'ffmpeg error').strip()[:300]}",
                        )
                    tmp.replace(out)

        if not clean:
            return FileResponse(out, media_type="video/mp4", headers=headers)

        try:
            spans = render_mod.parse_preview_mutes(mutes)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        mm = (mode or review_mute_mode(p)).lower()
        if mm not in ("all", "centre"):
            raise HTTPException(status_code=400, detail="mode must be 'all' or 'centre'")
        inside = [s for s in spans if s["end"] > clip_start and s["start"] < clip_start + clip_dur]
        from . import centre as centre_mod
        sig = hashlib.sha1(json.dumps(["loud music is a tag", mm, render_mod.duck_db(), centre_mod.loud_db(), [[round(s["start"], 3), round(s["end"], 3), s["mute_all"]]
                                            for s in sorted(inside, key=lambda s: s["start"])]]).encode()).hexdigest()[:12]
        cout = cfg.preview_dir / f"{key[:-4]}_clean_{sig}.mp4"
        if not cout.exists():
            with clip_lock:
                if not cout.exists():
                    try:
                        graph, _notes = render_mod.preview_audio_filter(p, aidx, clip_start, clip_dur, inside, mm, pre=pre)
                    except Exception as exc:
                        raise HTTPException(status_code=500, detail=f"Preview audio failed: {exc}")
                    tmp = cfg.preview_dir / f".tmp_{os.getpid()}_{cout.name}"
                    cmd = [
                        "ffmpeg", "-hide_banner", "-v", "error", "-y",
                        "-i", str(out),
                        "-ss", f"{clip_start - pre:.3f}", "-i", str(p),
                        *media.filter_complex_args(graph),
                        "-map", "0:v:0", "-map", "[a]",
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-ac", "2", "-t", f"{clip_dur:.3f}",
                        "-movflags", "+faststart", str(tmp),
                    ]
                    res = subprocess.run(cmd, capture_output=True, text=True)
                    if res.returncode != 0 or not tmp.exists():
                        tmp.unlink(missing_ok=True)
                        raise HTTPException(
                            status_code=500,
                            detail=f"Clean preview failed: {(res.stderr or 'ffmpeg error').strip()[:300]}",
                        )
                    tmp.replace(cout)
        headers["X-Clean"] = "1"
        headers["X-Mute-Mode"] = mm
        # the same URL can give different audio after a muting rule changes: the browser must ask again
        headers["Cache-Control"] = "no-cache"
        return FileResponse(cout, media_type="video/mp4", headers=headers)

    # ---------------------------------------------------------- Review UI support
    frame_dir = cfg.preview_dir / "frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    frame_lock = threading.Lock()
    media_info_cache: dict[tuple[str, int], dict[str, Any]] = {}

    @app.get("/api/reviews/pending")
    def api_reviews_pending() -> dict[str, Any]:
        """Titles whose review JSON is waiting for approval, newest update first."""
        out = []
        for it in index.all_items():
            rp = cfg.review_path(it["path"])
            if not rp.exists():
                continue
            try:
                doc = read_json(rp)
            except Exception:
                continue
            if doc.get("status", "pending_review") != "pending_review":
                continue
            cats: dict[str, int] = {}
            tiers: dict[str, int] = {}
            for s in doc.get("segments", []) or []:
                c = s.get("category") or "manual"
                cats[c] = cats.get(c, 0) + 1
                if s.get("tier"):
                    tiers[s["tier"]] = tiers.get(s["tier"], 0) + 1
            out.append({
                "id": it["id"],
                "name": it["name"],
                "filename": it["filename"],
                "rel_path": it["rel_path"],
                "library": it["library"],
                "duration": (doc.get("video") or {}).get("duration"),
                "updated_at": doc.get("updated_at"),
                "created_at": doc.get("created_at"),
                "segment_counts": _segment_counts(doc),
                "category_counts": cats,
                "tier_counts": tiers,
                "has_clean_edition": index.enrich(it, jobs)["has_clean_edition"],
            })
        out.sort(key=lambda x: (x.get("updated_at") or ""), reverse=True)
        return {"total": len(out), "items": out}

    @app.get("/api/media/{video_id}/info")
    def api_media_info(video_id: str) -> dict[str, Any]:
        """Container/codec info and whether a browser can play the original directly."""
        item = _require_video(video_id)
        p: Path = item["path"]
        key = (video_id, int(item["mtime"]))
        if key not in media_info_cache:
            media_info_cache[key] = _probe_streams(p)
        probe = media_info_cache[key]
        ok, why = _browser_playable(p, probe)
        if ok:   # streaming plays the first audio track: only valid when that is the film's main soundtrack
            akey = (video_id, item["mtime"])
            if akey not in clip_audio:
                try:
                    clip_audio[akey] = media.pick_audio_stream(p)
                except Exception:
                    clip_audio[akey] = 0
            if clip_audio[akey] != 0:
                ok, why = False, "the main soundtrack is not the first audio track (previews are made from the right one)"
        mime, _ = mimetypes.guess_type(str(p))
        return {
            "filename": p.name,
            "container": p.suffix.lower().lstrip("."),
            "mime": mime,
            "video_codec": probe.get("video_codec"),
            "audio_codec": probe.get("audio_codec"),
            "duration": probe.get("duration"),
            "browser_playable": ok,
            "reason": why,
            "stream_url": f"/api/media/{video_id}/stream",
        }

    def _clean_copy(item: dict[str, Any]) -> Path:
        path = index.enrich(item, jobs)["clean_edition_path"]
        if not path:
            raise HTTPException(status_code=404, detail="This film has no clean copy")
        return Path(path)

    @app.get("/api/media/{video_id}/clean")
    def api_clean_copy(video_id: str) -> dict[str, Any]:
        """What the finished clean copy holds: size, length and its tracks."""
        p = _clean_copy(_require_video(video_id))
        d = media.probe(p)
        keep = ("codec_type", "codec_name", "width", "height", "pix_fmt", "color_transfer", "color_primaries",
                "avg_frame_rate", "channels", "channel_layout", "start_time")
        return {"path": str(p), "size": p.stat().st_size, "duration": float(d["format"].get("duration") or 0),
                "streams": [{**{k: s[k] for k in keep if k in s}, "language": (s.get("tags") or {}).get("language"),
                             "title": (s.get("tags") or {}).get("title"),
                             "default": bool((s.get("disposition") or {}).get("default")),
                             "forced": bool((s.get("disposition") or {}).get("forced"))} for s in d["streams"]]}

    @app.get("/api/media/{video_id}/frame")
    def api_media_frame(
        video_id: str,
        t: float = Query(default=0.0, ge=0.0),
        w: int = Query(default=320, ge=64, le=1280),
        segment: str | None = Query(default=None),
        boxes: bool = Query(default=True),
        clean: bool = Query(default=False),
    ) -> FileResponse:
        """JPEG frame at time t (original timeline), optionally with a segment's detected boxes drawn.
        clean=true: from the finished clean copy, on its own timeline, to see blurs and colours as they came out."""
        item = _require_video(video_id)
        p: Path = item["path"]
        made = item["mtime"]
        if clean:
            p, segment = _clean_copy(item), None
            made = f"clean{p.stat().st_mtime}"
        draw: list[list[Any]] = []
        if segment and boxes:
            rp = cfg.review_path(p)
            if rp.exists():
                try:
                    doc = read_json(rp)
                except Exception:
                    doc = {}
                seg = next((s for s in doc.get("segments", []) if s.get("id") == segment), None)
                samples = [sm for sm in ((seg or {}).get("samples") or []) if isinstance(sm, dict)]
                if samples:
                    def _dist(sm: dict[str, Any]) -> float:
                        try:
                            return abs(float(sm.get("t", 0)) - t)
                        except (TypeError, ValueError):
                            return float("inf")
                    nearest = min(samples, key=_dist)
                    draw = [b for b in (nearest.get("boxes") or []) if isinstance(b, (list, tuple)) and len(b) >= 4]
        box_key = hashlib.sha1(json.dumps(draw, default=str).encode()).hexdigest()[:10] if draw else "nobox"
        out = frame_dir / f"{video_id}_{made}_{t:.2f}_{w}_{box_key}_v2.jpg"  # v2: correct seek, tone-mapped
        if not out.exists():
            with frame_lock:
                if not out.exists():
                    tmp = frame_dir / f".tmp_{os.getpid()}_{threading.get_ident()}_{out.name}"
                    # frames.write_jpeg: decoded from before t (a plain -ss on an .m2ts returns grey
                    # garbage), tone-mapped if HDR, the last frame if t is past the end
                    from . import frames as frames_mod
                    try:
                        ok = frames_mod.write_jpeg(p, t, tmp, width=w)
                        err = ""
                    except Exception as e:  # ffprobe/ffmpeg missing or failing
                        ok, err = False, str(e)
                    if not ok or not tmp.exists() or tmp.stat().st_size == 0:
                        tmp.unlink(missing_ok=True)
                        raise HTTPException(status_code=500, detail=(
                            "Frame extraction failed: " + (err or "nothing could be decoded").strip()[:300]))
                    if draw:
                        _draw_boxes(tmp, draw)
                    tmp.replace(out)
        return FileResponse(out, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})

    @app.get("/static/{name}")
    def static_file(name: str) -> FileResponse:
        m = _STATIC_NAME_RE.match(name)
        path = STATIC_DIR / name
        if not m or not path.is_file():
            raise HTTPException(status_code=404, detail="Not found")
        return FileResponse(path, media_type=_STATIC_TYPES[m.group(1)], headers={"Cache-Control": "no-cache"})

    @app.get("/api/jobs")
    def api_list_jobs() -> dict[str, Any]:
        return {"jobs": jobs.list_jobs()}

    @app.get("/api/jobs/{job_id}")
    def api_get_job(job_id: str) -> dict[str, Any]:
        j = jobs.get_job(job_id)
        if not j:
            raise HTTPException(status_code=404, detail="Job not found")
        return j

    @app.post("/api/jobs/{job_id}/cancel")
    def api_cancel_job(job_id: str) -> dict[str, Any]:
        """Stop a queued or running job. A running one answers with "cancelling" and is "cancelled" a moment later."""
        j = jobs.get_job(job_id)
        if j and j["kind"] == "analyze" and j["status"] in ("queued", "running"):
            item = index.get(j["video_id"])
            if item:
                auto.leave_alone(item)      # first, so the watcher cannot queue the film again in between
        try:
            done = jobs.cancel(job_id)
        except CannotCancel as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        if done is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return done

    def _enqueue_analyze(body: AnalyzeRequest, item: dict[str, Any], origin: str = "user", reason: str | None = None):
        video: Path = item["path"]
        backend = (body.backend or os.environ.get("CLEANFILTER_WHISPER_BACKEND") or "auto").strip().lower()
        if backend not in ("auto", "whispercpp", "faster-whisper"):
            raise HTTPException(status_code=400, detail=f"Unknown backend {backend!r}")
        model = (body.model or "").strip()
        if not model or model == "auto":
            if os.environ.get("CLEANFILTER_WHISPER_MODEL"):
                model = cfg.whisper_model
            else:
                from .profanity import default_model, resolve_backend
                try:
                    model = default_model(resolve_backend(backend))
                except SystemExit:
                    model = "large-v3-turbo"

        cmd = [
            sys.executable, "-m", "cleanfilter", "analyze", str(video),
            "--source", body.source,
            "--backend", backend,
            "--model", model,
            "--tiers", body.tiers,
            "--fps", str(body.fps),
            "--threshold", str(body.threshold),
            "--policy", body.policy,
        ]
        if body.no_profanity:
            cmd.append("--no-profanity")
        if body.no_nudity:
            cmd.append("--no-nudity")
        cmd.append("--scenes" if body.scenes else "--no-scenes")
        cmd.append("--crude" if body.crude else "--no-crude")
        if body.thorough is not None:
            cmd.append("--thorough" if body.thorough else "--no-thorough")
        if body.transcribe_again:
            cmd.append("--transcribe-again")
        if body.overwrite:
            cmd.append("--overwrite")
        if cfg.review_dir:
            cmd += ["--review-dir", str(cfg.review_dir)]
        if cfg.work_dir:
            cmd += ["--work-dir", str(cfg.work_dir)]

        job = jobs.enqueue(
            kind="analyze",
            video_id=body.video_id,
            video_path=video,
            cmd=cmd,
            options=body.model_dump(),
            expected_output=str(review.new_review_path(video, cfg.review_dir, cfg.work_dir)),
            origin=origin,
            reason=reason,
        )
        return job

    @app.post("/api/jobs/analyze")
    def api_start_analyze(body: AnalyzeRequest) -> dict[str, Any]:
        item = _require_video(body.video_id)
        return _enqueue_analyze(body, item).summary()

    @app.post("/api/jobs/render")
    def api_start_render(body: RenderRequest) -> dict[str, Any]:
        item = _require_video(body.video_id)
        video: Path = item["path"]
        rp = cfg.review_path(video)
        if not rp.exists():
            raise HTTPException(status_code=400, detail="No review file found; run Analyze first")
        doc = read_json(rp)
        if doc.get("status") != "approved":
            raise HTTPException(status_code=400, detail="Review file must be approved before rendering")

        omode = (body.output_mode or cfg.output_mode or "same-folder").strip().lower()
        if omode not in ("same-folder", "separate-dir", "clean-library"):
            raise HTTPException(status_code=400, detail=f"Invalid output mode: {omode!r}")
        try:
            expected, out_dir_path = cfg.target_path(video, omode)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if out_dir_path:
            out_dir_path.mkdir(parents=True, exist_ok=True)

        cmd = [
            sys.executable, "-m", "cleanfilter", "render", str(video),
            "--edl", str(rp),
            "--edition", cfg.edition,
            "--encoder", body.encoder,
            "--codec", body.codec,
            "--blur-method", body.blur_method,
        ]
        if omode == "clean-library":
            cmd += ["--output", str(expected)]   # the render creates the title folder; the original is never touched
        elif out_dir_path:
            cmd += ["--out-dir", str(out_dir_path)]
        if body.keep_other_audio:
            cmd.append("--keep-other-audio")
        for flag, val, ok in (("--picture", body.picture or out_saved.get("picture"), render_mod.PICTURES),
                              ("--sound", body.sound or out_saved.get("sound"), render_mod.SOUNDS),
                              ("--loudness", body.loudness or out_saved.get("loudness"), loud_mod.LOUDNESS),
                              ("--cuts", body.cuts or out_saved.get("cuts"), ("blank", "splice"))):
            if val:
                if val not in ok:
                    raise HTTPException(status_code=400, detail=f"Invalid {flag[2:]}: {val!r}")
                cmd += [flag, val]
        if body.bleep:
            cmd.append("--bleep")
        if body.overwrite:
            cmd.append("--overwrite")
        if body.full_encode:
            cmd.append("--full-encode")
        if body.verify_fix:
            cmd.append("--verify-fix")
        elif body.verify:
            cmd.append("--verify")
        if body.mute_mode:
            if body.mute_mode not in ("all", "centre"):
                raise HTTPException(status_code=400, detail=f"Invalid mute mode: {body.mute_mode!r}")
            cmd += ["--mute-mode", body.mute_mode]

        job = jobs.enqueue(
            kind="render",
            video_id=body.video_id,
            video_path=video,
            cmd=cmd,
            options=body.model_dump(),
            plex_scan=body.plex_scan,
            expected_output=str(expected),
        )
        return job.summary()

    @app.post("/api/jobs/verify")
    def api_start_verify(body: VerifyRequest) -> dict[str, Any]:
        """Check mutes: build the review's clean audio, transcribe it, list listed words still audible."""
        item = _require_video(body.video_id)
        video: Path = item["path"]
        rp = cfg.review_path(video)
        if not rp.exists():
            raise HTTPException(status_code=400, detail="No review file found; run Analyze first")
        cmd = [sys.executable, "-m", "cleanfilter", "verify", str(video), "--review", str(rp)]
        if body.fix:
            cmd.append("--fix")
        job = jobs.enqueue(
            kind="verify",
            video_id=body.video_id,
            video_path=video,
            cmd=cmd,
            options=body.model_dump(),
            expected_output=str(verify_mod.verify_path_for(rp)),
        )
        return job.summary()

    @app.get("/api/review/{video_id}/verify")
    def api_get_verify(video_id: str) -> dict[str, Any]:
        """The newest verification result of this film (from Check mutes, verify, or a render)."""
        item = _require_video(video_id)
        rp = cfg.review_path(item["path"])
        vp = verify_mod.verify_path_for(rp)
        if not vp.exists():
            return {"result": None}
        return {"result": read_json(vp)}

    @app.post("/api/plex/scan")
    def api_plex_scan(video_id: str | None = None) -> dict[str, Any]:
        """Ask Plex to look for changes: the folder of one title, or every movie and TV library without one."""
        if not plex.is_configured():
            raise HTTPException(status_code=400, detail="PLEX_URL and PLEX_TOKEN are not configured")
        target = None
        if video_id:
            item = _require_video(video_id)
            target = item["path"]
        return plex.trigger_scan(target, analyze=False)

    # ---------------------------------------------------------- Auto-analysis and ratings (separate block)
    # Logic lives in ratings.py and autoanalyze.py; these are thin endpoints. Off by default.
    rating_svc = ratings_mod.RatingService(config_dir() / "ratings-cache.json")
    index.rating_lookup = rating_svc.lookup

    def _auto_enqueue(item: dict[str, Any], options: dict[str, Any], reason: str) -> dict[str, Any]:
        opts = {k: v for k, v in options.items() if v is not None}
        body = AnalyzeRequest(video_id=item["id"], **opts)
        return _enqueue_analyze(body, item, origin="auto", reason=reason).summary()

    auto = autoanalyze.AutoAnalyzer(
        index=index, jobs=jobs, ratings=rating_svc, web_settings=cfg,
        enqueue=_auto_enqueue, config_dir=config_dir(),
    )
    app.state.auto = auto
    app.state.ratings = rating_svc
    if os.environ.get("CLEANFILTER_AUTO_THREAD", "1") != "0":
        auto.start()
        if rating_svc.plex_available():  # warm the ratings cache without blocking startup
            threading.Thread(target=rating_svc.refresh_plex, name="cleanfilter-ratings", daemon=True).start()

    def _auto_payload() -> dict[str, Any]:
        return {
            "settings": auto.get_settings().to_dict(),
            "status": auto.status(),
            "scales": {"movie": ratings_mod.MOVIE_SCALE, "tv": ratings_mod.TV_SCALE},
            "libraries": index.list_items(jobs)["libraries"],
            "plex_configured": rating_svc.plex_available(),
            "plex_age_seconds": rating_svc.plex_age(),
            "plex_error": rating_svc.last_error,
        }

    @app.get("/api/auto")
    def api_auto_get() -> dict[str, Any]:
        return _auto_payload()

    @app.put("/api/auto")
    def api_auto_put(body: AutoSettingsPatch) -> dict[str, Any]:
        try:
            auto.update_settings(body.model_dump(exclude_none=True))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return _auto_payload()

    @app.post("/api/auto/queue-existing")
    def api_auto_queue_existing(body: QueueExistingRequest) -> dict[str, Any]:
        """Library-wide: without confirm=true this only reports how many items it would queue."""
        if not body.confirm:
            prev = auto.preview_existing()
            prev.pop("_paths", None)
            return {"confirmed": False, **prev}
        try:
            return {"confirmed": True, **auto.queue_existing(body.expected_count)}
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @app.post("/api/ratings/refresh")
    def api_ratings_refresh() -> dict[str, Any]:
        return rating_svc.refresh_plex(force=True)

    # ---------------------------------------------------------- Sign in with Plex (separate block)
    # Logic lives in plexauth.py, the only code that talks to plex.tv. No response below ever carries a token.
    plex_auth = plexauth.PlexAuth(config_dir)
    app.state.plexauth = plex_auth
    rating_svc.path_map_fn = lambda: plexauth.load_path_map(config_dir())

    def _plex_state() -> dict[str, Any]:
        st = plex_auth.status()
        st["servers"] = plex_auth.servers() if st["choosing_server"] else []
        st["path_map"] = plexauth.load_path_map(config_dir())
        return st

    def _plex_changed() -> None:
        rating_svc.reload_paths()
        threading.Thread(target=lambda: rating_svc.refresh_plex(force=True), name="cleanfilter-ratings", daemon=True).start()

    @app.get("/api/plex/auth")
    def api_plex_auth() -> dict[str, Any]:
        return _plex_state()

    @app.post("/api/plex/auth/start")
    def api_plex_auth_start() -> dict[str, Any]:
        try:
            return plex_auth.start()
        except plexauth.PlexAuthError as exc:
            raise HTTPException(status_code=502, detail=str(exc))

    @app.get("/api/plex/auth/poll")
    def api_plex_auth_poll() -> dict[str, Any]:
        try:
            res = plex_auth.poll()
        except plexauth.PlexAuthError as exc:
            raise HTTPException(status_code=502, detail=str(exc))
        return {**res, **_plex_state()} if res.get("state") == "signed_in" else {**res, "pin_pending": plex_auth.status()["pin_pending"]}

    @app.post("/api/plex/auth/choose")
    def api_plex_auth_choose(body: PlexChooseRequest) -> dict[str, Any]:
        try:
            plex_auth.choose(body.server_id, url=body.url, connection_index=body.connection_index)
        except plexauth.PlexAuthError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        _plex_changed()
        return _plex_state()

    @app.post("/api/plex/auth/sign-out")
    def api_plex_auth_sign_out() -> dict[str, Any]:
        plex_auth.sign_out()
        return _plex_state()

    @app.put("/api/plex/paths")
    def api_plex_paths(body: PlexPathsRequest) -> dict[str, Any]:
        plexauth.save_path_map(config_dir(), body.map)
        rating_svc.reload_paths()
        return _plex_state()

    @app.get("/api/plex/test")
    def api_plex_test() -> dict[str, Any]:
        """Server name, library sections with their paths, and whether each maps onto this app's library roots."""
        url, token, source = plexauth.effective_connection(config_dir())
        if not (url and token):
            raise HTTPException(status_code=400, detail="Plex is not connected")
        index.ensure_scanned()
        with index._lock:
            sample = [str(v["path"]) for v in index._by_id.values()]
        try:
            res = plexauth.connection_test(
                url, token, [str(p) for p in cfg.libraries], plexauth.load_path_map(config_dir()),
                sample, plex_auth._http)
        except plexauth.PlexAuthError as exc:
            raise HTTPException(status_code=502, detail=str(exc))
        return {**res, "source": source}

    # ---------------------------------------------------------- output settings (logic in outsettings.py)
    def _output_payload() -> dict[str, Any]:
        lib = cfg.clean_library
        return {"output_mode": cfg.output_mode, "clean_library": str(lib) if lib else None,
                "clean_library_ok": bool(lib and lib.is_dir()), **_render_defaults()}

    @app.get("/api/output")
    def api_output() -> dict[str, Any]:
        return _output_payload()

    @app.put("/api/output")
    def api_output_save(body: OutputRequest) -> dict[str, Any]:
        vals = body.model_dump()
        moved = False
        try:
            if vals["output_mode"] == "clean-library":
                text = vals["clean_library"] or (str(cfg.clean_library) if cfg.clean_library else "")
                folder = outsettings.check_clean_library(text, cfg.libraries, [it["path"] for it in index.all_items()])
                vals["clean_library"] = str(folder)
                moved = folder != cfg.clean_library
            else:
                vals["clean_library"] = None  # keep the folder picked earlier; it is not in use now
            saved = outsettings.save(config_dir(), vals)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"Could not save the settings: {exc}")
        out_saved.clear()
        out_saved.update(saved)
        _apply_output()
        if moved:
            threading.Thread(target=index.scan, name="cleanfilter-rescan", daemon=True).start()
        return _output_payload()

    @app.get("/api/folders")
    def api_folders(path: str = Query(default="")) -> dict[str, Any]:
        """Folder names for the picker; files are never listed."""
        try:
            return outsettings.browse(path, cfg.libraries)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/folders")
    def api_folders_create(body: FolderRequest) -> dict[str, Any]:
        try:
            return {"path": str(outsettings.make_folder(body.parent, body.name))}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # ---------------------------------------------------------- language model (logic in llm.py)
    # No response below ever carries the API key, only "set" or "not set".
    @app.get("/api/llm")
    def api_llm() -> dict[str, Any]:
        return llm.status(config_dir())

    @app.put("/api/llm")
    def api_llm_save(body: LLMRequest) -> dict[str, Any]:
        """An empty key keeps the stored one, unless the URL now points to another server."""
        if llm.status(config_dir())["env_overrides"]:
            raise HTTPException(status_code=409, detail="The connection comes from the CLEANFILTER_LLM_* settings of this app")
        try:
            llm.save(config_dir(), str(body.url or ""), str(body.model or ""), str(body.key or ""))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return llm.status(config_dir())

    @app.delete("/api/llm")
    def api_llm_forget() -> dict[str, Any]:
        llm.forget(config_dir())
        return llm.status(config_dir())

    @app.post("/api/llm/test")
    def api_llm_test(body: LLMRequest) -> dict[str, Any]:
        """One tiny request with what the form holds (saved or not)."""
        try:
            if llm.status(config_dir())["env_overrides"]:
                conn = llm.load(config_dir())
                if not conn["configured"]:
                    raise ValueError(conn["error"] or "CLEANFILTER_LLM_KEY is not set")
            else:
                conn = llm.merge(config_dir(), str(body.url or ""), str(body.model or ""), str(body.key or ""))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {**llm.test_connection(conn, config_dir()), "usage": llm.usage_total(config_dir())}

    crude_try_lock = threading.Lock()
    crude_try_cues: dict[tuple, list[str]] = {}     # reading them out of a film can take minutes

    @app.post("/api/media/{video_id}/crude-try")
    def api_crude_try(video_id: str, body: CrudeTryRequest) -> dict[str, Any]:
        """Ask the language model about a film's subtitle lines, for example with another wording, and return what
        it flags. The review is neither read nor changed. This uses the provider's tokens like an analysis does."""
        from . import crude, crude_llm
        from .scenes import _subtitle_sources
        path: Path = _require_video(video_id)["path"]
        conn = llm.load(config_dir())
        if not conn["configured"]:
            raise HTTPException(status_code=400, detail=conn["error"] or "No language model is set up")
        if not crude_try_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="Another try is still running")
        try:
            st = path.stat()
            key = (str(path), st.st_size, st.st_mtime)
            if key not in crude_try_cues:
                srcs = _subtitle_sources(path)
                full = [s for s in srcs if not s.get("forced")] or srcs
                if not full:
                    raise HTTPException(status_code=400, detail="This film has no text subtitles")
                best = max(full, key=lambda s: len(s["cues"]))
                crude_try_cues.clear()
                crude_try_cues[key] = [crude.clean_line(c["text"]) for c in best["cues"]]
            texts = crude_try_cues[key]
            client = llm.Client(conn)
            try:
                v = crude_llm.judge(texts, client, system=body.system)
            except (llm.LLMError, OSError, ValueError) as exc:
                raise HTTPException(status_code=502, detail=str(exc))
            finally:
                llm.record_usage(config_dir(), client.usage, "crude lines")
            return {"texts": texts, "usage": client.usage, "unread": sorted(v.unread),
                    "flags": [{"line": i, "score": f.score, "category": f.category, "words": f.words, "reason": f.reason}
                              for i, f in sorted(v.flags.items())]}
        finally:
            crude_try_lock.release()

    @app.get("/api/llm/balance")
    def api_llm_balance() -> dict[str, Any]:
        """The saved account's balance; null when the provider has no such endpoint or does not answer."""
        conn = llm.load(config_dir())
        return {"balance": llm.Client(conn).balance() if conn["configured"] else None}

    # Branding assets (favicon, touch icon, header logo) from the static folder.
    def _static_asset(name: str, media_type: str):
        def handler() -> FileResponse:
            path = STATIC_DIR / name
            if not path.is_file():
                raise HTTPException(status_code=404, detail=f"{name} missing")
            return FileResponse(path, media_type=media_type)
        return handler

    for _route, _name, _type in (
        ("/favicon.ico", "favicon.ico", "image/x-icon"),
        ("/apple-touch-icon.png", "apple-touch-icon.png", "image/png"),
        ("/apple-touch-icon-precomposed.png", "apple-touch-icon.png", "image/png"),
        ("/logo-128.png", "logo-128.png", "image/png"),
    ):
        app.add_api_route(_route, _static_asset(_name, _type), methods=["GET"], include_in_schema=False)

    return app
