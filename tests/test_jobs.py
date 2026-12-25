"""Job steps, percentage, time left, and cancelling a real tree of processes."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from cleanfilter import jobs as J
from cleanfilter.jobsteps import Progress, StepTimes, plan

FILM = 7200.0
LISTEN = "[whisper-progress] whisper.cpp large-v3-turbo x / y ({:.1f}/7200.0s)"
ANALYZE_LOG = [
    "[profanity] subtitles-first analysis, mode=full, subtitles=eng, backend=whispercpp model=large-v3-turbo (gpu)",
    "[audio] decoding audio track(s) 0 once", "[audio] decoded in 180.0s",
    LISTEN.format(0), LISTEN.format(3600), LISTEN.format(7200),
    "[thorough] second pass on the centre channel of 5.1 (6 ch)", LISTEN.format(0), LISTEN.format(7200),
    "[closepass] 210 listed words in the subtitles, 18 more heard only by Whisper",
    "[closepass] Whisper on 300 windows in 90.0s",
    "[profanity] A: B (2024).mkv: 228 mute segments via whisper in 700s",
    "[nudity-start] scanning x at 2.0 fps (~14400 frames, 2:00:00)",
    "[nudity-progress] 7200/14400 frames 1:00:00 / 2:00:00 (3600.0/7200.0s)",
    "[nudity-progress] 14400/14400 frames 2:00:00 / 2:00:00 (7200.0/7200.0s)",
    "[nudity-confirm] 1/2 1:11:13 confirmed (14/36 frames)", "[nudity-confirm] 2/2 1:12:13 unconfirmed (1/36 frames)",
    "[nudity] x: 1 segments from 14400 frames in 600s (decoder nvdec; 1 confirmed, 0 unconfirmed kept for review)",
    "[scenes] loading model", "[scenes-progress] 10/20 frames 1:00:00 / 2:00:00 (3600.0/7200.0s)",
    "[scenes] reading subtitles", "[scenes] x: 7 segments (2 suggested cuts) in 200s",
    "[crude] reading subtitles", "[crude] judging lines: 40% (800/2000)", "[crude] timing 31 lines on the audio",
    "[crude] x: 40 crude-sentence segments (31 muted, rest review-only) from 1 transcript + 2 subtitle lines in 60s",
    "[centre] audio stream 0 (5.1): deciding 259 mutes",
    "[analyze] x: 276 segments, status=pending_review, 1800s (15.0s per minute) -> x.json",
]
RENDER_LOG = [
    "[audio] decoding audio track(s) 0 once", "[audio] decoded in 170.0s",
    "[verify] round 1: building the clean audio of stream 0 (centre muting)", LISTEN.format(3600), LISTEN.format(7200),
    "[verify] listening closely to 228 mutes",
    "[verify] close check: 12 mutes with a listed word, 2 of them only guessed, 10 really heard",
    "[verify] round 1: 10 listed words still recognisable (10 in a mute, 0 with no segment)",
    "[verify] round 1: widened/added 10 segments",
    "[verify] round 2: listening to 9 window(s) around the 10 segments the last fix changed", LISTEN.format(7200),
    "[verify] round 2: 0 listed words still recognisable (0 in a mute, 0 with no segment)",
    "[verify] 10 listed words recognisable before the fix, 0 in the last of 2 check(s) (500s)",
    '[verify-result] {"initial_count": 10, "remaining": 0, "fix": true}',
    "[centre] audio stream 0 (5.1): checking 228 mutes",
    "ffmpeg -hide_banner -v error -stats -y -i x", "frame= 1 fps=0.0 q=0.0 size= 1kB time=00:30:00.00 bitrate=1 speed=9x",
    "frame= 1 fps=0.0 q=0.0 size= 1kB time=02:00:00.00 bitrate=1 speed=9x",
    "[render] picture and sound done in 840s",
    "[render] -> /x.mkv  (900s, video: y, mutes=228 cuts=0 blanked=3 blurs=1, picture: 1080p-sdr, sound: both)",
]


def states(p: Progress) -> dict[str, str]:
    return {s.id: s.state for s in p.steps}


class TestPlan(unittest.TestCase):
    def test_options_decide_the_steps(self) -> None:
        self.assertEqual(plan("analyze", {"no_profanity": True, "no_nudity": True, "scenes": True, "crude": False}),
                         ["scenes", "finish"])
        self.assertEqual(plan("analyze", {"source": "subs", "no_nudity": True, "scenes": False, "crude": False}),
                         ["subs", "finish"])
        self.assertNotIn("dialogue", plan("analyze", {"thorough": False}))
        self.assertEqual(plan("render", {"verify": True, "verify_fix": True}, True),
                         ["vsound", "vlisten", "vclose", "repair", "prepare", "encode", "write", "plex"])
        self.assertEqual(plan("render", {"verify": True, "verify_fix": False}),
                         ["prepare", "encode", "write", "vsound", "vlisten", "vclose"])
        self.assertEqual(plan("render", {"verify": False, "verify_fix": False}), ["prepare", "encode", "write"])
        self.assertNotIn("repair", plan("verify", {"fix": False}))


class TestProgress(unittest.TestCase):
    def run_log(self, p: Progress, lines: list[str], step: float = 60.0) -> list[float]:
        p.film_s, now, seen = FILM, 0.0, []
        p.begin(now)
        for ln in lines:
            now += step
            p.feed(ln, now)
            seen.append(p.percent(now))
            self.assertLessEqual(sum(s.state == "running" for s in p.steps), 1, ln)
        p.end(now, ok=True)
        self.assertEqual(seen, sorted(seen), "the percentage went backwards")
        self.assertLessEqual(seen[-1], 99.0)
        return seen

    def test_a_whole_analysis(self) -> None:
        p = Progress("analyze", {})
        self.run_log(p, ANALYZE_LOG)
        self.assertEqual(set(states(p).values()), {"done"})
        res = {s.id: s.result for s in p.steps if s.result}
        self.assertEqual(res, {"timing": "228 mutes", "confirm": "1 find", "scenes": "7 finds, 2 suggested cuts",
                               "crude": "40 lines, 31 muted", "finish": "276 items to review"})

    def test_a_whole_render_does_not_sit_at_98(self) -> None:
        p = Progress("render", {}, plex_scan=True)
        seen = self.run_log(p, RENDER_LOG)
        self.assertLess(seen[0], 15)
        self.assertLess(seen[RENDER_LOG.index("[render] picture and sound done in 840s") - 3], 60)
        res = {s.id: s.result for s in p.steps if s.result}
        self.assertEqual(res, {"vclose": "10 words still heard", "repair": "10 repairs, no listed word is heard",
                               "write": "228 mutes, 3 blanked scenes, 1 blur"})

    def test_steps_that_were_not_needed_are_skipped(self) -> None:
        p = Progress("analyze", {"no_nudity": True, "scenes": False, "crude": False})
        self.run_log(p, ["[profanity] using the saved transcript (9000 words); nothing is transcribed again",
                         "[closepass] 210 listed words in the subtitles, 18 more heard only by Whisper",
                         "[audio] decoding audio track(s) 0 once", "[audio] decoded in 100.0s",
                         "[profanity] x: 228 mute segments via whisper in 10s"])
        self.assertEqual(states(p), {"sound": "skipped", "listen": "skipped", "dialogue": "skipped", "timing": "done",
                                     "finish": "done"})
        p = Progress("render", {})
        self.run_log(p, ["[verify] could not run: no whisper", "ffmpeg -hide_banner",
                         "frame=1 time=00:10:00.00 bitrate=1"])
        self.assertEqual([states(p)[k] for k in ("vsound", "repair", "prepare", "encode")],
                         ["skipped", "skipped", "done", "done"])

    def test_a_check_after_a_small_change_says_so(self) -> None:
        p = Progress("render", {})
        self.run_log(p, ["[verify] nothing changed since the last check: not listening again", "ffmpeg -hide_banner"])
        self.assertEqual([states(p)[k] for k in ("vlisten", "vclose", "repair", "encode")],
                         ["skipped", "skipped", "skipped", "done"])
        p = Progress("render", {})
        self.run_log(p, ["[audio] using the kept audio of track(s) 0",
                         "[verify] 1 place(s) changed since the last check: listening only there",
                         "[verify] round 1: building the clean audio of stream 0 (centre muting)", LISTEN.format(12),
                         "[verify] round 1: 0 listed words still recognisable (0 in a mute, 0 with no segment)"])
        s = {x.id: x for x in p.steps}["vlisten"]
        self.assertEqual((s.result, s.learn), ("no listed word is heard; only where the review changed", False))

    def test_the_whole_film_again_is_shown_in_the_repair(self) -> None:
        p = Progress("render", {})
        p.film_s = FILM
        p.begin(0)
        for ln in (*RENDER_LOG[:RENDER_LOG.index("[verify] round 2: 0 listed words still recognisable (0 in a mute, 0 with no segment)") + 1],
                   "[verify] round 3: listening to the whole film again (pass 2)",
                   "[verify] round 3: building the clean audio of stream 0 (centre muting)", LISTEN.format(3600)):
            p.feed(ln, 1)
        self.assertEqual(p.current.id, "repair")
        self.assertTrue(p.current.detail.startswith("listening to the whole film again (pass 2): 1:00:00 / "))
        p.feed('[verify-result] {"remaining": 0, "settled": false}', 2)
        self.assertIn("there may be more", {x.id: x for x in p.steps}["repair"].result)

    def test_two_audio_tracks_share_the_listening(self) -> None:
        p = Progress("verify", {})
        p.film_s = FILM
        p.begin(0)
        for ln in ("[audio] using the kept audio of track(s) 0", "[audio] decoding audio track(s) 2 once", "[verify] round 1: building the clean audio of stream 0 (x)",
                   LISTEN.format(7200), "[verify] listening closely to 9 mutes"):
            p.feed(ln, 1)
        self.assertEqual(p.current.id, "vlisten")
        self.assertAlmostEqual(p.current.part, 0.5)

    def test_the_encoder_starting_over_does_not_go_back(self) -> None:
        p = Progress("render", {"verify": False, "verify_fix": False})
        p.film_s = FILM
        p.begin(0)
        p.feed("frame=1 time=01:00:00.00 bitrate=1", 100)
        at = p.percent(100)
        p.feed("[render] the GPU decode / tone-map route failed; converting on the CPU instead (slower)", 101)
        p.feed("frame=1 time=00:01:00.00 bitrate=1", 160)
        self.assertEqual(p.percent(160), at)
        self.assertEqual(p.current.id, "encode")
        self.assertEqual(p.left(160), (None, None))     # the speed of the first try says nothing now


class TestTimeLeft(unittest.TestCase):
    def test_nothing_is_made_up(self) -> None:
        p = Progress("render", {"verify": False, "verify_fix": False})
        p.film_s = FILM
        p.begin(0)
        self.assertEqual(p.left(5), (None, None))
        p.feed("frame=1 time=00:01:00.00 bitrate=1", 10)
        self.assertEqual(p.left(10), (None, None))
        p.feed("frame=1 time=00:13:00.00 bitrate=1", 110)   # 12 min of film in 100 s
        job, step = p.left(110)
        self.assertAlmostEqual(step, 107 * 60 / 7.2, delta=1)
        self.assertIsNone(job, "saving the file was never timed on this machine")

    def test_earlier_jobs_are_the_basis_for_the_steps_to_come(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "times.json"
            times = StepTimes(path)
            p = Progress("render", {"verify": False, "verify_fix": False}, times=times)
            p.film_s = FILM
            p.begin(0)
            p.feed("ffmpeg -hide_banner", 12)
            p.feed("[render] picture and sound done in 840s", 852)
            p.feed("[render] -> x (…, mutes=1 cuts=0 blanked=0 blurs=0)", 972)
            p.end(972, ok=True)
            p.learn(times)
            again = Progress("render", {"verify": False, "verify_fix": False}, times=StepTimes(path))
            again.film_s = FILM / 2
            again.begin(0)
            job, step = again.left(0)
            self.assertAlmostEqual(job, 972 / 2, delta=1)
            self.assertEqual(again.left(4000)[0], None)      # far longer than before: no idea
            self.assertGreater(again.percent(3), 0)

    def test_short_clips_and_broken_files_teach_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "times.json"
            path.write_text('{"encode": "x"')
            times = StepTimes(path)
            p = Progress("render", {}, times=times)
            p.film_s = 20
            p.begin(0)
            p.end(9, ok=True)
            p.learn(times)
            self.assertEqual(times.rates, {})


# A stand-in for the command: it writes where a render writes, starts a child that ignores the polite signals
# and would go on for a minute, and that child starts one more.
FAKE = r"""
import os, shlex, signal, subprocess, sys, tempfile, time
out, pids, how = sys.argv[1:4]
work = tempfile.mkdtemp(prefix="cleanfilter-", dir=os.path.dirname(out))
main = os.path.join(work, "main.mkv")
open(main, "wb").write(b"half")
open(os.path.join(tempfile.mkdtemp(), "sound.wav"), "wb").write(b"half")
open(os.path.join(work, "done.mkv"), "wb").write(b"half")
print("ffmpeg -hide_banner -i x " + shlex.quote(main), flush=True)
for k in range(700): print("frame=%d time=00:00:00.10 bitrate=1" % k, "\nnote %d" % k, flush=True)   # more than the log holds
child = ("import signal,subprocess,sys,time\n"
         "[signal.signal(s, signal.SIG_IGN) for s in (signal.SIGTERM, signal.SIGINT)]\n"
         "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
         "open(sys.argv[1], 'a').write(str(p.pid) + ' ')\n"
         "time.sleep(60)")
p = subprocess.Popen([sys.executable, "-c", child, pids])
while not os.path.exists(pids): time.sleep(0.02)
open(pids, "a").write(f"{p.pid} {os.getpid()} ")
print("frame=1 time=00:00:01.00 bitrate=1", flush=True)
if how == "crash": sys.exit(3)
time.sleep(60)
"""


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def wait_for(what, seconds: float = 20.0) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        if what():
            return True
        time.sleep(0.02)
    return False


class CancelCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="cf-jobs-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.film = self.tmp / "Film's [1] (2024)" / "Film's [1] (2024).mkv"
        self.film.parent.mkdir()
        self.film.write_bytes(b"original")
        self.out = self.film.with_name("Film's [1] (2024) {edition-Clean}.mkv")
        self.pids = self.tmp / "pids"
        self.q = J.JobQueue()
        self.addCleanup(self.q.stop_running)

    def fake(self, how: str = "wait", video: str = "v", out: Path | None = None) -> J.Job:
        out = out or self.out
        return self.q.enqueue(kind="render", video_id=video, video_path=self.film, expected_output=str(out),
                              cmd=[sys.executable, "-c", FAKE, str(self.out), str(self.pids), how])

    def quick(self, video: str) -> J.Job:
        return self.q.enqueue(kind="verify", video_id=video, video_path=self.film, cmd=[sys.executable, "-c", "print(1)"])

    def running(self, job: J.Job) -> list[int]:
        self.assertTrue(wait_for(lambda: job.logs and job.logs[-1] == "frame=1 time=00:00:01.00 bitrate=1"), job.logs[1:])
        pids = [int(x) for x in self.pids.read_text().split()]
        self.assertTrue(all(alive(p) for p in pids))
        return pids

class TestCancel(CancelCase):
    @unittest.skipIf(os.name == "nt", "reads /proc")
    def test_running_job_takes_its_whole_tree_and_files_with_it(self) -> None:
        self.out.write_bytes(b"earlier clean copy")
        other = self.film.with_name("cleanfilter-other")     # not ours: it was there before
        other.mkdir()
        job = self.fake()
        pids = self.running(job)
        tmps = [p for p in Path(tempfile.gettempdir()).glob("cleanfilter-job-*") if any(p.rglob("sound.wav"))]
        self.assertTrue(tmps)
        nxt = self.quick("w")
        waiting = self.q.cancel(job.id)
        self.assertFalse([x for x in job.logs if x.startswith("ffmpeg ")], "the log must have moved past the command")
        self.assertEqual((waiting["status"], waiting["cancelling"]), ("running", True))
        self.assertTrue(wait_for(lambda: job.status != "running"))
        self.assertEqual((job.status, job.error, job.cancelling), ("cancelled", None, False))
        self.assertTrue(wait_for(lambda: not any(alive(p) for p in pids), 3), "a process outlived the job")
        self.assertEqual(sorted(p.name for p in self.film.parent.iterdir()),
                         sorted([self.film.name, self.out.name, other.name]))
        self.assertEqual((self.film.read_bytes(), self.out.read_bytes()), (b"original", b"earlier clean copy"))
        self.assertFalse(any(p.exists() for p in tmps))
        s = job.summary()
        self.assertEqual((s["left_s"], [x["state"] for x in s["steps"]].count("stopped")), (None, 1))
        self.assertTrue(wait_for(lambda: nxt.status == "done"), "the next job did not run")

    def test_queued_job_never_starts(self) -> None:
        first, second, third = self.fake(), self.quick("b"), self.quick("c")
        self.running(first)
        self.assertEqual(self.q.cancel(second.id)["status"], "cancelled")
        self.assertEqual([j["id"] for j in self.q.active_jobs()], [first.id, third.id])
        self.q.cancel(first.id)
        self.assertTrue(wait_for(lambda: third.status == "done"))
        self.assertEqual((second.status, second.started_at, second.logs), ("cancelled", None, []))

    def test_what_cannot_be_cancelled(self) -> None:
        job = self.quick("a")
        self.assertTrue(wait_for(lambda: job.status == "done"))
        with self.assertRaises(J.CannotCancel):
            self.q.cancel(job.id)
        self.assertIsNone(self.q.cancel("nope"))
        self.assertEqual(job.status, "done")

    def test_cancel_before_the_command_has_started(self) -> None:
        gate = threading.Event()
        with mock.patch.object(J.media, "duration", side_effect=lambda p: gate.wait(10) and 1.0):
            job = self.fake()
            self.assertTrue(wait_for(lambda: job.status == "running"))
            self.q.cancel(job.id)
            gate.set()
            self.assertTrue(wait_for(lambda: job.status == "cancelled"))
        self.assertFalse(self.pids.exists())


class TestAroundCancel(CancelCase):
    def test_the_same_film_can_be_started_again_while_the_old_job_stops(self) -> None:
        job = self.fake()
        self.running(job)
        self.q.cancel(job.id)
        self.assertNotEqual(self.fake("crash").id, job.id)

    def test_a_crash_is_still_an_error_and_leaves_no_files(self) -> None:
        job = self.fake("crash")
        self.assertTrue(wait_for(lambda: job.status == "error"))
        self.assertIn("exit 3", job.error)
        self.assertEqual([p.name for p in self.film.parent.iterdir()], [self.film.name])
        if os.name != "nt":
            pids = [int(p) for p in self.pids.read_text().split()]
            self.assertTrue(wait_for(lambda: not any(alive(p) for p in pids), 3), "a child outlived the crash")

    def test_pruning_drops_old_finished_jobs_only(self) -> None:
        with mock.patch.object(J, "MAX_JOBS_KEPT", 3):
            first = self.fake()
            self.running(first)
            rest = [self.quick(f"p{i}") for i in range(5)]
            self.assertEqual(len(self.q.list_jobs()), 6)      # all still to run
            self.q.cancel(rest[0].id)
            last = self.quick("z")
            ids = [j["id"] for j in self.q.list_jobs()]
            self.assertNotIn(rest[0].id, ids)
            self.assertIn(first.id, ids)
            self.assertIn(last.id, ids)
        self.q.cancel(first.id)

    def test_windows_ends_the_job_object_or_the_tree(self) -> None:
        tree = J.ProcessTree.__new__(J.ProcessTree)
        tree.proc = mock.Mock(pid=42)
        tree.windows = True     # this one only: a job of an earlier test may still be ending in its own thread
        with mock.patch.object(J.subprocess, "run") as run:
            k = mock.Mock()
            k.TerminateJobObject.return_value = 1
            tree._job = (k, 7)
            tree.kill()
            k.TerminateJobObject.assert_called_once_with(7, 1)
            run.assert_not_called()
            tree._job = None
            tree.kill()
            self.assertEqual(run.call_args[0][0], ["taskkill", "/PID", "42", "/T", "/F"])


class TestCancelApi(unittest.TestCase):
    def setUp(self) -> None:
        from fastapi.testclient import TestClient
        from cleanfilter.web import WebSettings, create_app
        self.tmp = Path(tempfile.mkdtemp(prefix="cf-cancel-api-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.film = self.tmp / "Movies" / "Film (2024)" / "Film (2024).mkv"
        self.film.parent.mkdir(parents=True)
        self.film.write_bytes(b"original")
        env = mock.patch.dict(os.environ, {"CLEANFILTER_CONFIG": str(self.tmp / "config"), "CLEANFILTER_AUTO_THREAD": "0"})
        env.start()
        self.addCleanup(env.stop)
        self.app = create_app(WebSettings(libraries=[self.tmp / "Movies"], preview_dir=self.tmp / "p",
                                          review_dir=self.tmp / "r", work_dir=self.tmp / "w"))
        self.c = TestClient(self.app)
        self.vid = self.c.get("/api/library").json()["items"][0]["id"]

    def wait(self, jid: str, status: str) -> dict:
        self.assertTrue(wait_for(lambda: self.c.get(f"/api/jobs/{jid}").json()["status"] == status),
                        self.c.get(f"/api/jobs/{jid}").json())
        return self.c.get(f"/api/jobs/{jid}").json()

    def test_the_watcher_does_not_queue_a_cancelled_film_again(self) -> None:
        auto = self.app.state.auto
        auto.settings.enabled = True
        auto.settings.unknown_policy = "analyze"
        auto.tracker.stable_seconds = 0
        old = time.time() - 9999
        os.utime(self.film, (old, old))
        real = J.ProcessTree
        slow = [sys.executable, "-c", "import time; print('up', flush=True); time.sleep(60)"]
        with mock.patch.object(J, "ProcessTree", side_effect=lambda cmd, env: real(slow, env)):
            jid = self.c.post("/api/jobs/analyze", json={"video_id": self.vid}).json()["id"]
            auto.tick()
            auto.tick()
            self.assertEqual([b["path"] for b in auto._backlog], [str(self.film)])   # waits for the user's own job
            r = self.c.post(f"/api/jobs/{jid}/cancel")
            self.assertEqual(r.status_code, 200)
            j = self.wait(jid, "cancelled")
            self.assertIsNone(j["error"])
            for _ in range(3):
                auto.tick()
            self.assertEqual([x["id"] for x in self.c.get("/api/jobs").json()["jobs"]], [jid])
            self.assertEqual(auto.status()["history"][0]["reason"], "you cancelled its analysis")
            self.assertIsNone(self.c.get("/api/library").json()["items"][0]["active_job"])
            auto.queue_existing()       # asked for by hand: that is not "by itself"
            auto.tick()
            again = self.c.get("/api/jobs").json()["jobs"][0]
            self.assertNotEqual(again["id"], jid)
            self.c.post(f"/api/jobs/{again['id']}/cancel")
            self.wait(again["id"], "cancelled")

    def test_answers_for_jobs_that_are_over_or_unknown(self) -> None:
        self.assertEqual(self.c.post("/api/jobs/nope/cancel").status_code, 404)
        jid = self.c.post("/api/jobs/analyze", json={"video_id": self.vid, "no_nudity": True, "scenes": False,
                                                     "crude": False, "source": "subs"}).json()["id"]
        self.wait(jid, "error")     # not a video
        r = self.c.post(f"/api/jobs/{jid}/cancel")
        self.assertEqual((r.status_code, r.json()["detail"]), (409, "This job is already finished"))


class TestClosingTheApp(unittest.TestCase):
    @unittest.skipIf(os.name == "nt", "reads /proc")
    def test_the_job_does_not_outlive_the_app(self) -> None:
        code = ("import sys,time\nfrom pathlib import Path\nfrom cleanfilter.jobs import JobQueue\n"
                "j = JobQueue().enqueue(kind='verify', video_id='v', video_path=Path('x'),\n"
                "  cmd=[sys.executable, '-c', 'import os,time; print(os.getpid(), flush=True); time.sleep(60)'])\n"
                "while len(j.logs) < 2: time.sleep(0.02)\nprint(j.logs[1])\n")
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(wait_for(lambda: not alive(int(r.stdout)), 3))


class TestSafeWrites(unittest.TestCase):
    def test_json_is_replaced_whole(self) -> None:
        from cleanfilter.segments import write_json
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "r.json"
            write_json(p, {"a": 1})
            with mock.patch("pathlib.Path.write_text", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                write_json(p, {"a": 2})
            self.assertEqual(json.loads(p.read_text()), {"a": 1})
            write_json(p, {"a": 3})
            self.assertEqual((json.loads(p.read_text()), len(list(Path(td).iterdir()))), ({"a": 3}, 1))


if __name__ == "__main__":
    unittest.main()
