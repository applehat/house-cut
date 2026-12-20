"""FastAPI web UI and API for cleanfilter."""
from __future__ import annotations

import hashlib
import mimetypes
import os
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
from pydantic import BaseModel, Field

from . import __version__, devices, encoders, media, plex, review
from .cli import VIDEO_EXTS, config_dir, whisper_status, wordlist_path
from .jobs import JobQueue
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
        (os.environ.get("CLEANFILTER_OUTPUT_MODE") or "same-folder").strip().lower()
    ))
    output_dir: Path | None = field(default_factory=lambda: (
        Path(os.environ["CLEANFILTER_OUTPUT_DIR"]) if os.environ.get("CLEANFILTER_OUTPUT_DIR") else None
    ))
    edition: str = field(default_factory=lambda: os.environ.get("CLEANFILTER_EDITION") or "Clean")
    whisper_model: str = field(default_factory=lambda: os.environ.get("CLEANFILTER_WHISPER_MODEL") or "small")
    preview_dir: Path = field(default_factory=lambda: Path(tempfile.gettempdir()) / "cleanfilter-previews")

    def effective_output_dir(self, override_mode: str | None = None) -> Path | None:
        mode = (override_mode or self.output_mode or "same-folder").strip().lower()
        if mode == "separate-dir":
            return self.output_dir or (config_dir() / "output")
        return None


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

    def _is_excluded(self, p: Path) -> bool:
        if any(part.startswith(".") for part in p.parts):
            return True
        if "{edition-" in p.name.lower():
            return True
        out_dir = self.settings.output_dir
        if out_dir:
            try:
                p.resolve().relative_to(out_dir.resolve())
                return True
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
                if self._is_excluded(p):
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

    def enrich(self, item: dict[str, Any], jobs: JobQueue) -> dict[str, Any]:
        video: Path = item["path"]
        rp = review.review_path_for(video, self.settings.review_dir)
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

        same_clean = edition_output_path(video, self.settings.edition, None)
        sep_dir = self.settings.effective_output_dir("separate-dir")
        sep_clean = edition_output_path(video, self.settings.edition, sep_dir) if sep_dir else None
        clean_path = None
        if same_clean.exists():
            clean_path = str(same_clean)
        elif sep_clean and sep_clean.exists():
            clean_path = str(sep_clean)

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
        }

    def list_items(
        self,
        jobs: JobQueue,
        *,
        q: str = "",
        library: str = "",
        status: str = "all",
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
    output_mode: str | None = None  # "same-folder" | "separate-dir"
    overwrite: bool = True
    plex_scan: bool = True


class SegmentModel(BaseModel):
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


class ReviewUpdateRequest(BaseModel):
    segments: list[SegmentModel]


class ApproveRequest(BaseModel):
    by: str = "web-ui"


# ------------------------------------------------------------------ App factory
def create_app(settings: WebSettings | None = None) -> FastAPI:
    cfg = settings or WebSettings()
    cfg.preview_dir.mkdir(parents=True, exist_ok=True)
    index = LibraryIndex(cfg)
    index.scan()
    jobs = JobQueue(on_complete=lambda _job: index.scan())

    info_cache: dict[str, Any] = {}
    info_lock = threading.Lock()
    clip_lock = threading.Lock()

    app = FastAPI(title="CleanFilter", version=__version__)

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
            "edition": cfg.edition,
            "whisper_model": cfg.whisper_model,
            "whisper": whisper_status(),
            "whisper_backend_default": os.environ.get("CLEANFILTER_WHISPER_BACKEND") or "auto",
            "plex_configured": plex.is_configured(),
        }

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
    ) -> dict[str, Any]:
        return index.list_items(jobs, q=q, library=library, status=status)

    @app.post("/api/library/refresh")
    def api_library_refresh() -> dict[str, Any]:
        index.scan()
        return index.list_items(jobs)

    @app.get("/api/review/{video_id}")
    def api_get_review(video_id: str) -> dict[str, Any]:
        item = _require_video(video_id)
        enriched = index.enrich(item, jobs)
        rp = review.review_path_for(item["path"], cfg.review_dir)
        if not rp.exists():
            return {"video": enriched, "review": None}
        doc = read_json(rp)
        return {"video": enriched, "review": doc}

    @app.put("/api/review/{video_id}")
    def api_put_review(video_id: str, body: ReviewUpdateRequest) -> dict[str, Any]:
        item = _require_video(video_id)
        rp = review.review_path_for(item["path"], cfg.review_dir)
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
            }
            if s.label is not None:
                seg_dict["label"] = s.label
            if s.tier is not None:
                seg_dict["tier"] = s.tier
            if s.samples is not None:
                seg_dict["samples"] = s.samples
            new_segs.append(seg_dict)

        changed = doc.get("segments") != new_segs
        doc["segments"] = new_segs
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

    @app.post("/api/review/{video_id}/approve")
    def api_approve_review(video_id: str, body: ApproveRequest | None = None) -> dict[str, Any]:
        item = _require_video(video_id)
        rp = review.review_path_for(item["path"], cfg.review_dir)
        if not rp.exists():
            raise HTTPException(status_code=404, detail="No review file found; run Analyze first")
        doc = read_json(rp)
        errs = review.validate(doc)
        if errs:
            raise HTTPException(status_code=400, detail="; ".join(errs))
        by = (body.by if body and body.by else "web-ui").strip()
        approved = review.approve(rp, by=by)
        return {"video": index.enrich(item, jobs), "review": approved}

    @app.get("/api/media/{video_id}/stream")
    def api_stream_media(video_id: str) -> FileResponse:
        """Serve original video with HTTP Range support (Starlette FileResponse)."""
        item = _require_video(video_id)
        p: Path = item["path"]
        mime, _ = mimetypes.guess_type(str(p))
        return FileResponse(p, media_type=mime or "application/octet-stream", filename=p.name)

    @app.get("/api/media/{video_id}/clip")
    def api_media_clip(
        video_id: str,
        start: float = Query(ge=0.0),
        end: float = Query(gt=0.0),
        pad: float = Query(default=3.0, ge=0.0, le=15.0),
    ) -> FileResponse:
        """Generate (and cache) a short browser-playable H.264/AAC MP4 preview clip around a segment."""
        item = _require_video(video_id)
        p: Path = item["path"]
        clip_start = max(0.0, round(start - pad, 2))
        clip_dur = min(45.0, max(1.0, round((end + pad) - clip_start, 2)))

        key = f"{video_id}_{item['mtime']}_{clip_start:.2f}_{clip_dur:.2f}.mp4"
        out = cfg.preview_dir / key
        if not out.exists():
            with clip_lock:
                if not out.exists():
                    tmp = cfg.preview_dir / f".tmp_{os.getpid()}_{key}"
                    cmd = [
                        "ffmpeg", "-hide_banner", "-v", "error", "-y",
                        "-ss", f"{clip_start:.3f}",
                        "-i", str(p),
                        "-t", f"{clip_dur:.3f}",
                        "-map", "0:v:0",
                        "-map", "0:a:0?",
                        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
                        "-vf", "scale='min(960,iw)':-2",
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

        return FileResponse(
            out,
            media_type="video/mp4",
            headers={
                "X-Clip-Start": f"{clip_start:.3f}",
                "X-Clip-Duration": f"{clip_dur:.3f}",
                "Cache-Control": "public, max-age=3600",
            },
        )

    @app.get("/api/jobs")
    def api_list_jobs() -> dict[str, Any]:
        return {"jobs": jobs.list_jobs()}

    @app.get("/api/jobs/{job_id}")
    def api_get_job(job_id: str) -> dict[str, Any]:
        j = jobs.get_job(job_id)
        if not j:
            raise HTTPException(status_code=404, detail="Job not found")
        return j

    @app.post("/api/jobs/analyze")
    def api_start_analyze(body: AnalyzeRequest) -> dict[str, Any]:
        item = _require_video(body.video_id)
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
            expected_output=str(review.review_path_for(video, cfg.review_dir)),
        )
        return job.summary()

    @app.post("/api/jobs/render")
    def api_start_render(body: RenderRequest) -> dict[str, Any]:
        item = _require_video(body.video_id)
        video: Path = item["path"]
        rp = review.review_path_for(video, cfg.review_dir)
        if not rp.exists():
            raise HTTPException(status_code=400, detail="No review file found; run Analyze first")
        doc = read_json(rp)
        if doc.get("status") != "approved":
            raise HTTPException(status_code=400, detail="Review file must be approved before rendering")

        out_dir_path = cfg.effective_output_dir(body.output_mode)
        if out_dir_path:
            out_dir_path.mkdir(parents=True, exist_ok=True)
        expected = edition_output_path(video, cfg.edition, out_dir_path)

        cmd = [
            sys.executable, "-m", "cleanfilter", "render", str(video),
            "--edl", str(rp),
            "--edition", cfg.edition,
            "--encoder", body.encoder,
            "--codec", body.codec,
            "--blur-method", body.blur_method,
        ]
        if out_dir_path:
            cmd += ["--out-dir", str(out_dir_path)]
        if body.bleep:
            cmd.append("--bleep")
        if body.overwrite:
            cmd.append("--overwrite")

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

    @app.post("/api/plex/scan")
    def api_plex_scan(video_id: str | None = None) -> dict[str, Any]:
        if not plex.is_configured():
            raise HTTPException(status_code=400, detail="PLEX_URL and PLEX_TOKEN are not configured")
        target = None
        if video_id:
            item = _require_video(video_id)
            target = item["path"]
        return plex.trigger_scan(target)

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
