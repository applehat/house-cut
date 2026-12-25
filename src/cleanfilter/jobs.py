"""Single-worker sequential background job queue for analyze and render."""
from __future__ import annotations

import atexit
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import audiocache, media, plex
from .jobsteps import Progress, StepTimes

FINAL = ("done", "error", "cancelled")   # a job in one of these states never changes again
ENCODER_RE = re.compile(r"(frame|size)= ?")   # ffmpeg's progress ("size=" when the picture is copied)
MAX_LOG_LINES = 600
MAX_JOBS_KEPT = 60


def _iso_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class CannotCancel(Exception):
    """The job is over already, or its work is and only the last bit of bookkeeping is left."""


class ProcessTree:
    """A command and everything it starts (ffmpeg, whisper-cli, ...), so that all of it can be stopped.

    Linux: the command leads its own process group. Windows: it is put in a job object, which its children
    join by themselves; stopping either is one call that leaves nobody the time to start something new."""

    windows = os.name == "nt"

    def __init__(self, cmd: list[str], env: dict[str, str] | None = None) -> None:
        self._job: Any = None
        kw: dict[str, Any] = {} if os.name == "nt" else {"start_new_session": True}
        self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, env=env, bufsize=0, **kw)
        if os.name == "nt":
            self._job = self._job_object()

    def _job_object(self) -> Any:
        try:
            import ctypes
            from ctypes import wintypes
            k = ctypes.WinDLL("kernel32", use_last_error=True)
            k.CreateJobObjectW.restype = wintypes.HANDLE
            k.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
            k.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            k.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
            k.CloseHandle.argtypes = [wintypes.HANDLE]
            job = k.CreateJobObjectW(None, None)
            if not job:
                return None
            if not k.AssignProcessToJobObject(job, int(self.proc._handle)):
                k.CloseHandle(job)
                return None
            return k, job
        except (OSError, AttributeError, TypeError, ValueError):
            return None

    def kill(self) -> None:
        if self.windows:
            if self._job is None or not self._job[0].TerminateJobObject(self._job[1], 1):
                subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"], capture_output=True)
        else:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass

    def close(self) -> None:
        """After the command has ended: release the handle (Windows), and collect killed children that were
        handed to us because we are the first process of a container (Linux)."""
        if os.name == "nt":
            if self._job is not None:
                self._job[0].CloseHandle(self._job[1])
                self._job = None
            return
        try:
            while os.waitpid(-self.proc.pid, os.WNOHANG)[0]:
                pass
        except OSError:
            pass


class Leftovers:
    """What a stopped or crashed command leaves behind: its temporary folder (every job gets its own),
    half-decoded sound in the audio cache and, for a render, its working folder next to the output. An earlier clean copy and the original are never
    touched: a render writes elsewhere and only puts the finished file in place at the very end."""

    def __init__(self, job: "Job") -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="cleanfilter-job-"))
        self.began = time.time()
        self.job_id = job.id
        self.out = Path(job.expected_output) if job.kind == "render" and job.expected_output else None
        self.before: set[Path] = set()
        self.new_dirs: list[Path] = []
        if self.out is not None:
            self.new_dirs = [p for p in self.out.parents if not p.exists()]   # the innermost first
            self.before = set(self._work_dirs())

    def env(self) -> dict[str, str]:
        return {**{k: str(self.tmp) for k in ("TMPDIR", "TEMP", "TMP")}, audiocache.JOB_ENV: self.job_id}

    def _work_dirs(self) -> list[Path]:
        return [p for p in self.out.parent.glob("cleanfilter-*") if p.is_dir()] if self.out is not None else []

    def clean(self, kept: list[str], ok: bool) -> None:
        self._rmtree(self.tmp)
        if ok:
            return
        audiocache.clear_job(self.job_id)
        if any("download" in x for x in kept):
            self._partial_downloads()
        if self.out is None:
            return
        commands = [x for x in kept if x.startswith("ffmpeg ")]
        for d in self._work_dirs():
            if d in self.before:
                continue
            if any(d.name in c for c in commands):   # its random name is in this job's own command
                self._rmtree(d)
            else:
                self._rmdir(d)      # made, but nothing written yet; another render's would not be empty for long
        for d in self.new_dirs:
            self._rmdir(d)

    def _partial_downloads(self) -> None:
        """Half-downloaded models. The app's own downloads carry its process id in the name."""
        from .whispercpp import models_dir
        try:
            for p in models_dir().rglob("*.part*"):
                if p.is_file() and not p.name.endswith(f".part{os.getpid()}") and p.stat().st_mtime >= self.began:
                    p.unlink()
        except OSError:
            pass

    @staticmethod
    def _rmdir(d: Path) -> None:
        try:
            d.rmdir()
        except OSError:
            pass    # not empty, or not there

    @staticmethod
    def _rmtree(d: Path) -> None:
        for _ in range(10):     # Windows lets go of a killed process's files a moment later
            shutil.rmtree(d, ignore_errors=True)
            if not d.exists():
                return
            time.sleep(0.3)


@dataclass
class Job:
    id: str
    kind: str  # "analyze" | "render" | "verify"
    video_id: str
    video_path: str
    video_name: str
    cmd: list[str]
    options: dict[str, Any] = field(default_factory=dict)
    status: str = "queued"  # queued | running | done | error | cancelled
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
    cancelling: bool = False  # the user asked to stop it; its processes are being ended
    steps: Progress | None = None
    kept: list[str] = field(default_factory=list)  # log lines the clean-up needs, also after the log has moved on

    def __post_init__(self) -> None:
        if self.steps is None:
            self.steps = Progress(self.kind, self.options, self.cmd, self.plex_scan)

    def refresh(self) -> None:
        """Bring stage and percentage up to date; a step that prints nothing still moves on with the clock."""
        if self.status == "running":
            self.progress = self.steps.percent(time.monotonic())
            self.stage = "stopping" if self.cancelling else self.steps.stage() or self.stage

    def summary(self) -> dict[str, Any]:
        self.refresh()
        now = time.monotonic()
        left, step_left = self.steps.left(now) if self.status == "running" and not self.cancelling else (None, None)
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
            "cancelling": self.cancelling,
            "steps": self.steps.as_list(now),
            "left_s": None if left is None else round(left),
            "step_left_s": None if step_left is None else round(step_left),
        }

    def detail(self) -> dict[str, Any]:
        d = self.summary()
        d["options"] = self.options
        d["logs"] = list(self.logs)
        return d


class JobQueue:
    """Runs one analyze/render job at a time with live log capture and progress."""

    def __init__(self, on_complete: Any = None, times_path: Path | None = None) -> None:
        """times_path: where to remember how long each step takes on this machine (for the time left)."""
        self._times = StepTimes(times_path)
        self._tree: ProcessTree | None = None   # of the running job
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._q: queue.Queue[str] = queue.Queue()
        self._on_complete = on_complete
        self._worker = threading.Thread(target=self._run_loop, name="cleanfilter-worker", daemon=True)
        self._worker.start()
        # a job's processes are in a group of their own, so Ctrl+C on the app does not reach them
        atexit.register(self.stop_running)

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
                if existing.video_id == video_id and existing.kind == kind and existing.status not in FINAL \
                        and not existing.cancelling:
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
            job.steps = Progress(kind, job.options, cmd, plex_scan and plex.is_configured(), self._times)
            self._jobs[jid] = job
            self._order.append(jid)
            over = [j for j in self._order if self._jobs[j].status in FINAL]
            for old_id in over[:max(0, len(self._order) - MAX_JOBS_KEPT)]:   # the oldest finished ones
                self._order.remove(old_id)
                del self._jobs[old_id]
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
                if j.status not in FINAL and (origin is None or j.origin == origin)
            ]

    def active_for_video(self, video_id: str) -> dict[str, Any] | None:
        with self._lock:
            for jid in reversed(self._order):
                j = self._jobs.get(jid)
                if j and j.video_id == video_id and j.status not in FINAL:
                    return j.summary()
        return None

    def cancel(self, job_id: str) -> dict[str, Any] | None:
        """Stop a queued or running job. Returns its summary (None: no such job); a running one is "cancelling"
        until its processes are gone. Raises CannotCancel when there is nothing left to stop."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.status in ("done", "error"):
                raise CannotCancel("This job is already finished")
            if job.status == "queued":
                self._set_cancelled(job)
            elif job.status == "running" and not job.cancelling:
                tree = self._tree
                if tree is not None and tree.proc.poll() is not None:
                    raise CannotCancel("This job is just finishing")
                job.cancelling = True
                if tree is not None:    # else it is about to start, and looks at `cancelling` first
                    tree.kill()
            return job.summary()

    def stop_running(self) -> None:
        """The app is closing: do not leave ffmpeg and Whisper working for nobody."""
        with self._lock:
            running = [j.id for j in self._jobs.values() if j.status == "running"]
        for jid in running:
            try:
                self.cancel(jid)
            except CannotCancel:
                pass
        end = time.time() + 5
        while running and time.time() < end and any(self._jobs[j].status == "running" for j in running):
            time.sleep(0.05)

    @staticmethod
    def _set_cancelled(job: Job) -> None:
        job.steps.end(time.monotonic(), ok=False)
        job.status = job.stage = "cancelled"
        job.cancelling = False
        job.finished_at = _iso_now()

    def _append_log(self, job: Job, line: str) -> None:
        line = line.rstrip("\r\n")
        if not line:
            return
        with self._lock:
            if ENCODER_RE.match(line) and job.logs and ENCODER_RE.match(job.logs[-1]):
                job.logs[-1] = line     # the encoder reports twice a second: only the newest is of use
                return
            if line.startswith("ffmpeg ") or "download" in line:
                job.kept = [*job.kept[-50:], line]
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
            if line.startswith("[centre] channel-group transcription skipped"):
                job.warning = job.warning or ("The other speakers could not be checked for muted words, so some may "
                                              "still be heard there.")
            no_llm = "[crude] WARNING: THE LANGUAGE MODEL COULD NOT BE USED: "
            if line.startswith(no_llm):
                job.warning = ("Crude lines: the language model could not be used, so the weaker local filter was. "
                               + line[len(no_llm):])
            job.steps.feed(line, time.monotonic())
            job.refresh()

    def _run_loop(self) -> None:
        while True:
            jid = self._q.get()
            try:
                self._execute(jid)
            except Exception as exc:
                with self._lock:
                    job = self._jobs.get(jid)
                    if job:
                        job.steps.end(time.monotonic(), ok=False)
                        job.status = "error"
                        job.stage = "error"
                        job.error = f"{type(exc).__name__}: {exc}"
                        job.finished_at = _iso_now()
            finally:
                self._q.task_done()

    def _run(self, job: Job, cmd: list[str], env: dict[str, str]) -> int:
        """Run the command to its end, or until `cancel` kills it, reading its log on the way."""
        with self._lock:
            if job.cancelling:
                return -1
            tree = self._tree = ProcessTree(cmd, env)
        # read in a thread of its own: a pipe stays open for as long as any child has it
        reader = threading.Thread(target=self._read, args=(job, tree.proc.stdout), daemon=True)
        reader.start()
        rc = tree.proc.wait()
        if rc != 0:
            tree.kill()     # a command that crashed leaves its ffmpeg or Whisper running
        reader.join(timeout=15)
        if not reader.is_alive():
            tree.proc.stdout.close()
        tree.close()
        return rc

    def _read(self, job: Job, stream: Any) -> None:
        buf = bytearray()
        while True:
            ch = stream.read(1)
            if ch and ch not in (b"\n", b"\r"):
                buf.extend(ch)
                continue
            if buf:
                text = buf.decode("utf-8", errors="replace")
                self._append_log(job, text)
                self._update_progress(job, text)
                buf.clear()
            if not ch:
                return

    def _execute(self, jid: str) -> None:
        with self._lock:
            job = self._jobs.get(jid)
            if not job or job.status != "queued":   # cancelled while it waited
                return
            self._tree = None
            job.status = "running"
            job.started_at = _iso_now()
            job.stage = "starting"
            job.steps.begin(time.monotonic())

        try:
            dur = media.duration(Path(job.video_path))
            with self._lock:
                job.duration = dur
                job.steps.film_s = float(dur or 0.0)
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
        left = Leftovers(job)
        rc: int | None = None
        try:
            rc = self._run(job, cmd, {**env, **left.env()})
        finally:
            left.clean(job.kept, ok=rc == 0)
        if rc != 0:
            with self._lock:
                if job.cancelling:
                    self._set_cancelled(job)
                    job.logs.append("Cancelled")
                    return
                job.steps.end(time.monotonic(), ok=False)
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
                job.steps.start("plex", time.monotonic())
            self._append_log(job, "[plex] Triggering Plex library scan...")
            scan_res = plex.trigger_scan(job.expected_output or job.video_path)
            result["plex_scan"] = scan_res
            if scan_res.get("ok"):
                self._append_log(job, f"[plex] Refreshed: {scan_res.get('refreshed')}")
            else:
                self._append_log(job, f"[plex] Scan warning: {scan_res.get('error') or scan_res.get('errors')}")

        with self._lock:
            job.steps.end(time.monotonic(), ok=True)
            job.steps.learn(self._times)
            job.cancelling = False      # the work was finished before the cancel reached it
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
