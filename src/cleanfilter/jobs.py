"""Single-worker sequential background job queue for analyze and render."""
from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import media, plex

FFMPEG_TIME_RE = re.compile(r"time=(\d+):(\d+):(\d+(?:\.\d+)?)")
# '[whisper-progress] <backend> <model> <pos> / <dur> (<pos>s/<dur>s)' printed by both backends
WHISPER_PROGRESS_RE = re.compile(
    r"\[whisper-progress\]\s+(\S+)\s+(\S+)\s+\S+\s+/\s+\S+\s+\(([\d.]+)/([\d.]+)s\)"
)
WHISPER_START_RE = re.compile(r"\[whisper\] backend=(\S+) model=(\S+)")
WHISPER_BAND = (20.0, 55.0)  # progress band used by the transcription stage
# '[nudity-progress] <n>/<total> frames <pos> / <dur> (<pos>s/<dur>s)'
NUDITY_PROGRESS_RE = re.compile(
    r"\[nudity-progress\]\s+(\d+)/(\S+)\s+frames\s+(\S+)\s+/\s+(\S+)\s+\(([\d.]+)/([\d.]+)s\)"
)
NUDITY_BAND = (55.0, 92.0)  # progress band used by the nudity scan
# '[scenes-progress] <n>/<total> frames <pos> / <dur> (<pos>s/<dur>s)' from scenes.detect
SCENES_PROGRESS_RE = re.compile(
    r"\[scenes-progress\]\s+(\d+)/(\d+)\s+frames\s+\S+\s+/\s+\S+\s+\(([\d.]+)/([\d.]+)s\)"
)
SCENES_BAND = (92.0, 97.5)  # sex-scene stage (optional, runs after nudity, before writing the review)


def whisper_band_progress(pos: float, dur: float) -> float:
    """Map transcription position to the 20..55 % progress band."""
    lo, hi = WHISPER_BAND
    if dur <= 0:
        return lo
    frac = min(1.0, max(0.0, pos / dur))
    return lo + (hi - lo) * frac
MAX_LOG_LINES = 600
MAX_JOBS_KEPT = 60


def _clock(s: float) -> str:
    s = max(0, int(s))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def _iso_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _parse_ffmpeg_time(line: str) -> float | None:
    m = FFMPEG_TIME_RE.search(line)
    if not m:
        return None
    h, mn, s = int(m.group(1)), int(m.group(2)), float(m.group(3))
    return h * 3600.0 + mn * 60.0 + s


@dataclass
class Job:
    id: str
    kind: str  # "analyze" | "render" | "verify"
    video_id: str
    video_path: str
    video_name: str
    cmd: list[str]
    options: dict[str, Any] = field(default_factory=dict)
    status: str = "queued"  # queued | running | done | error
    stage: str = "queued"
    progress: float = 0.0
    duration: float | None = None
    created_at: str = field(default_factory=_iso_now)
    started_at: str | None = None
    finished_at: str | None = None
    logs: list[str] = field(default_factory=list)
    result: dict[str, Any] | None = None
    error: str | None = None
    plex_scan: bool = False
    expected_output: str | None = None
    origin: str = "user"  # "user" | "auto" (started by the auto-analysis watcher)
    reason: str | None = None  # why an automatic job was started, e.g. "new, rated R"
    llm_usage: dict[str, Any] | None = None  # language-model tokens this job used, summed over its passes
    warning: str | None = None  # something the job worked around that its owner should fix
    verify: dict[str, Any] | None = None  # summary of the verification pass (verify jobs, and after a render)

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "video_id": self.video_id,
            "video_name": self.video_name,
            "status": self.status,
            "stage": self.stage,
            "progress": round(self.progress, 1),
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
            "result": self.result,
            "log_count": len(self.logs),
            "origin": self.origin,
            "reason": self.reason,
            "llm_usage": self.llm_usage,
            "warning": self.warning,
        }

    def detail(self) -> dict[str, Any]:
        d = self.summary()
        d["options"] = self.options
        d["logs"] = list(self.logs)
        return d


class JobQueue:
    """Runs one analyze/render job at a time with live log capture and progress."""

    def __init__(self, on_complete: Any = None) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._q: queue.Queue[str] = queue.Queue()
        self._on_complete = on_complete
        self._worker = threading.Thread(target=self._run_loop, name="cleanfilter-worker", daemon=True)
        self._worker.start()

    def enqueue(
        self,
        *,
        kind: str,
        video_id: str,
        video_path: Path,
        cmd: list[str],
        options: dict[str, Any] | None = None,
        plex_scan: bool = False,
        expected_output: str | None = None,
        origin: str = "user",
        reason: str | None = None,
    ) -> Job:
        with self._lock:
            for jid in reversed(self._order):
                existing = self._jobs[jid]
                if existing.video_id == video_id and existing.kind == kind and existing.status in ("queued", "running"):
                    return existing
            jid = uuid.uuid4().hex[:10]
            job = Job(
                id=jid,
                kind=kind,
                video_id=video_id,
                video_path=str(video_path),
                video_name=video_path.name,
                cmd=cmd,
                options=options or {},
                plex_scan=plex_scan,
                expected_output=expected_output,
                origin=origin,
                reason=reason,
            )
            self._jobs[jid] = job
            self._order.append(jid)
            while len(self._order) > MAX_JOBS_KEPT:
                old_id = self._order.pop(0)
                if self._jobs.get(old_id) and self._jobs[old_id].status in ("done", "error"):
                    self._jobs.pop(old_id, None)
        self._q.put(jid)
        return job

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._jobs[jid].summary() for jid in reversed(self._order) if jid in self._jobs]

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            j = self._jobs.get(job_id)
            return j.detail() if j else None

    def active_jobs(self, origin: str | None = None) -> list[dict[str, Any]]:
        """Queued or running jobs, optionally only those started by `origin` ("user" / "auto")."""
        with self._lock:
            return [
                j.summary() for j in self._jobs.values()
                if j.status in ("queued", "running") and (origin is None or j.origin == origin)
            ]

    def active_for_video(self, video_id: str) -> dict[str, Any] | None:
        with self._lock:
            for jid in reversed(self._order):
                j = self._jobs.get(jid)
                if j and j.video_id == video_id and j.status in ("queued", "running"):
                    return j.summary()
        return None

    def _append_log(self, job: Job, line: str) -> None:
        line = line.rstrip("\r\n")
        if not line:
            return
        with self._lock:
            job.logs.append(line)
            if len(job.logs) > MAX_LOG_LINES:
                job.logs = job.logs[-MAX_LOG_LINES:]

    def _update_progress(self, job: Job, line: str) -> None:
        with self._lock:
            if line.startswith("[llm-usage] "):
                try:
                    u = json.loads(line[len("[llm-usage] "):])
                    old = job.llm_usage or {}
                    job.llm_usage = {k: v + old.get(k, 0) if isinstance(v, int) else v for k, v in u.items()}
                except (ValueError, AttributeError, TypeError):
                    pass
                return
            if line.startswith("[verify-result] "):
                try:
                    job.verify = json.loads(line[len("[verify-result] "):])
                except ValueError:
                    pass
                if isinstance(job.verify, dict) and job.verify.get("error"):
                    job.warning = "The mute check could not run, so some muted words may still be heard: " + job.verify["error"]
                return
            if line.startswith("[centre] channel-group transcription skipped"):
                job.warning = job.warning or ("The other speakers could not be checked for muted words, so some may "
                                              "still be heard there.")
            if line.startswith("[verify]") or (job.kind == "verify" and line.startswith("[centre]")):
                rest = line.split("] ", 1)[-1]
                job.stage = ("checking mutes: " + rest)[:90]
                job.progress = max(job.progress, 15.0 if job.kind == "verify" else 98.0)
                return
            if job.kind == "verify":
                m = WHISPER_PROGRESS_RE.search(line)
                if m:
                    pos, dur = float(m.group(3)), float(m.group(4))
                    job.progress = max(job.progress, 20.0 + 70.0 * min(1.0, pos / dur if dur > 0 else 0.0))
                    job.stage = f"checking mutes: listening {_clock(pos)} / {_clock(dur)}"
                return
            if job.kind == "analyze":
                low = line.lower()
                m = WHISPER_PROGRESS_RE.search(line)
                ms = WHISPER_START_RE.search(line)
                if m:
                    backend, model, pos, dur = m.group(1), m.group(2), float(m.group(3)), float(m.group(4))
                    pct = whisper_band_progress(pos, dur)
                    if job.progress < WHISPER_BAND[1] + 0.01 or job.stage.startswith("profanity ("):
                        job.progress = max(job.progress, min(pct, WHISPER_BAND[1]))
                        job.stage = (f"profanity ({backend} {model}) {_clock(pos)} / {_clock(dur)}")
                    return
                if ms:
                    job.stage = f"profanity ({ms.group(1)} {ms.group(2)})"
                    job.progress = max(job.progress, WHISPER_BAND[0])
                    return
                mn = NUDITY_PROGRESS_RE.search(line)
                if mn:
                    n, total, pos_s, dur_s = mn.group(1), mn.group(2), mn.group(3), mn.group(4)
                    pos, dur = float(mn.group(5)), float(mn.group(6))
                    lo, hi = NUDITY_BAND
                    frac = min(1.0, max(0.0, pos / dur)) if dur > 0 else 0.0
                    job.progress = max(job.progress, lo + (hi - lo) * frac)
                    job.stage = f"nudity (nudenet) {pos_s} / {dur_s} ({n}/{total} frames)"
                    return
                if line.startswith("[nudity-confirm]"):
                    # "[nudity-confirm] 3/41 1:11:13 confirmed (14/36 frames)"
                    parts = line.split()
                    job.stage = f"nudity (confirming hits {parts[1] if len(parts) > 1 else ''})".strip()
                    job.progress = max(job.progress, NUDITY_BAND[1] - 1.0)
                    return
                if line.startswith("[nudity-download]"):
                    # "[nudity-download] 640m.onnx: 40% (41/104 MB, 12.3 MB/s)"
                    pct = re.search(r":\s*(\d+)%", line)
                    job.stage = "nudity (downloading 640m model" + (f" {pct.group(1)}%" if pct else "") + ")"
                    job.progress = max(job.progress, NUDITY_BAND[0])
                    return
                if line.startswith("[nudity-start]") or line.startswith("[nudity-decoder]"):
                    if line.startswith("[nudity-decoder]"):
                        job.stage = "nudity (nudenet, " + line.split("decoder=", 1)[-1].split(" ", 1)[0] + ")"
                    else:
                        job.stage = "nudity (nudenet)"
                    job.progress = max(job.progress, NUDITY_BAND[0])
                    return
                if line.startswith("[scenes"):
                    self._scenes_progress(job, line)
                    return
                if line.startswith("[crude] "):
                    self._crude_progress(job, line)
                    return
                if "[profanity]" in low:
                    job.stage = "profanity done"
                    job.progress = max(job.progress, 55.0)
                elif "[nudity]" in low:
                    job.stage = "nudity done"
                    job.progress = max(job.progress, 92.0)
                elif "[analyze]" in low:
                    job.stage = "writing review"
                    job.progress = max(job.progress, 98.0)
                elif "whisper" in low or "transcrib" in low:
                    job.stage = "profanity (whisper)"
                    job.progress = max(job.progress, 20.0)
                elif "nudenet" in low or "nudity" in low:
                    job.stage = "nudity scan"
                    job.progress = max(job.progress, 60.0)
            elif job.kind == "render":
                t = _parse_ffmpeg_time(line)
                if t is not None and job.duration and job.duration > 0:
                    pct = min(96.0, max(job.progress, (t / job.duration) * 95.0))
                    job.progress = pct
                    job.stage = f"encoding ({int(pct)}%)"
                elif "[render]" in line.lower():
                    job.stage = "finalizing"
                    job.progress = max(job.progress, 98.0)

    @staticmethod
    def _crude_progress(job: Job, line: str) -> None:
        """Stage for crude.detect lines (runs before writing the review)."""
        rest = line[len("[crude] "):]
        if rest.startswith("WARNING: THE LANGUAGE MODEL COULD NOT BE USED: "):
            job.warning = ("Crude lines: the language model could not be used, so the weaker local filter was. "
                           + rest.split(": ", 2)[2])
        pct = re.search(r":\s*(\d+)%", rest)
        if rest.startswith("downloading model"):
            job.stage = "crude sentences (downloading model" + (f" {pct.group(1)}%" if pct else "") + ")"
        elif rest.startswith("reading subtitles"):
            job.stage = "crude sentences (reading subtitles)"
        elif rest.startswith("scoring"):
            job.stage = "crude sentences (" + rest + ")"
        elif rest.startswith("asking ") or rest.startswith("timing "):
            job.stage = "crude sentences (" + rest + ")"
        elif rest.startswith("judging lines"):
            job.stage = "crude sentences (judging lines" + (f" {pct.group(1)}%" if pct else "") + ")"
        elif "crude-sentence segments" in rest:
            job.stage = "crude sentences done"
        else:
            return
        job.progress = max(job.progress, SCENES_BAND[1])

    @staticmethod
    def _scenes_progress(job: Job, line: str) -> None:
        """Stage/progress for scenes.detect lines (caller holds the lock)."""
        lo, hi = SCENES_BAND
        m = SCENES_PROGRESS_RE.search(line)
        if m:
            n, total, pos, dur = m.group(1), m.group(2), float(m.group(3)), float(m.group(4))
            frac = min(1.0, max(0.0, pos / dur)) if dur > 0 else 0.0
            # decoding/scoring is ~95 % of the stage; subtitles and aggregation are the rest
            job.progress = max(job.progress, lo + (hi - lo) * 0.95 * frac)
            job.stage = f"sex scenes (scoring {n}/{total} frames)"
            return
        if not line.startswith("[scenes] "):
            return
        rest = line[len("[scenes] "):]
        pct = re.search(r":\s*(\d+)%", rest)
        if rest.startswith("downloading model"):
            job.stage = "sex scenes (downloading model" + (f" {pct.group(1)}%" if pct else "") + ")"
        elif rest.startswith("loading model"):
            job.stage = "sex scenes (loading model)"
        elif rest.startswith("decoding keyframes"):
            job.stage = "sex scenes (decoding keyframes)"
        elif rest.startswith("scoring frames"):
            job.stage = "sex scenes (scoring frames)"
        elif rest.startswith("reading subtitles"):
            job.stage = "sex scenes (reading subtitles)"
            job.progress = max(job.progress, lo + (hi - lo) * 0.95)
        elif re.search(r": \d+ segments", rest):
            job.stage = "sex scenes done"
            job.progress = max(job.progress, hi)
            return
        else:
            return
        job.progress = max(job.progress, lo)

    def _run_loop(self) -> None:
        while True:
            jid = self._q.get()
            try:
                self._execute(jid)
            except Exception as exc:
                with self._lock:
                    job = self._jobs.get(jid)
                    if job:
                        job.status = "error"
                        job.stage = "error"
                        job.error = f"{type(exc).__name__}: {exc}"
                        job.finished_at = _iso_now()
            finally:
                self._q.task_done()

    def _execute(self, jid: str) -> None:
        with self._lock:
            job = self._jobs.get(jid)
            if not job:
                return
            job.status = "running"
            job.started_at = _iso_now()
            job.stage = "starting"
            job.progress = 5.0

        try:
            dur = media.duration(Path(job.video_path))
            with self._lock:
                job.duration = dur
        except Exception:
            pass

        env = os.environ.copy()
        src_dir = str(Path(__file__).resolve().parent.parent)
        existing_pp = env.get("PYTHONPATH", "")
        if src_dir not in existing_pp.split(os.pathsep):
            env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_pp}" if existing_pp else src_dir
        env["PYTHONUNBUFFERED"] = "1"

        self._append_log(job, f"$ {' '.join(job.cmd)}")
        cmd = list(job.cmd)
        # python -u: stream log lines live even if the environment drops PYTHONUNBUFFERED
        if len(cmd) >= 3 and Path(cmd[0]).name.startswith("python") and cmd[1] == "-m" and "-u" not in cmd[:2]:
            cmd.insert(1, "-u")
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            bufsize=0,
        )
        assert proc.stdout is not None
        buf = bytearray()
        while True:
            ch = proc.stdout.read(1)
            if not ch:
                if buf:
                    text = buf.decode("utf-8", errors="replace")
                    self._append_log(job, text)
                    self._update_progress(job, text)
                break
            if ch in (b"\n", b"\r"):
                if buf:
                    text = buf.decode("utf-8", errors="replace")
                    self._append_log(job, text)
                    self._update_progress(job, text)
                    buf.clear()
            else:
                buf.extend(ch)

        proc.stdout.close()
        rc = proc.wait()
        if rc != 0:
            with self._lock:
                job.status = "error"
                job.stage = "failed"
                job.finished_at = _iso_now()
                shown = [x for x in job.logs if not x.startswith(("[verify-result]", "[llm-usage]"))]
                last = shown[-1] if shown else f"exit code {rc}"
                job.error = f"Command failed (exit {rc}): {last}"
            return

        result: dict[str, Any] = {"exit_code": 0}
        if job.expected_output:
            result["output"] = job.expected_output
        if job.verify is not None:
            result["verify"] = job.verify
        if job.llm_usage is not None:
            result["llm_usage"] = job.llm_usage

        if job.kind == "render" and job.plex_scan and plex.is_configured():
            with self._lock:
                job.stage = "plex scan"
                job.progress = 98.0
            self._append_log(job, "[plex] Triggering Plex library scan...")
            scan_res = plex.trigger_scan(job.expected_output or job.video_path)
            result["plex_scan"] = scan_res
            if scan_res.get("ok"):
                self._append_log(job, f"[plex] Refreshed: {scan_res.get('refreshed')}")
            else:
                self._append_log(job, f"[plex] Scan warning: {scan_res.get('error') or scan_res.get('errors')}")

        with self._lock:
            job.status = "done"
            job.stage = "done"
            job.progress = 100.0
            job.result = result
            job.finished_at = _iso_now()

        if self._on_complete:
            try:
                self._on_complete(job)
            except Exception:
                pass
