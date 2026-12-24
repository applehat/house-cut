"""The step list against what the program really prints: a line that is worded differently must fail here, not on
the owner's Jobs tab.

Live tests run the real commands on small generated clips (models that are not in the test image are faked, the
lines around them are not). The files in fixtures/joblogs are complete logs of real runs on the synthetic clip."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from cleanfilter import audiocache, cli, jobs as J
from cleanfilter.jobsteps import KEPT, Progress, StepTimes
import test_repair_stable
import test_reuse
from test_jobs import wait_for
from test_reuse_picture import BLANK, HAVE_FFMPEG, MUTE, MUTE2

LOGS = Path(__file__).resolve().parent / "fixtures" / "joblogs"
SRC = Path(__file__).resolve().parents[1] / "src" / "cleanfilter"


def captured(fn) -> list[str]:
    """Everything `fn` and the programs it starts write to stderr."""
    sys.stderr.flush()
    with tempfile.TemporaryFile() as f:
        old = os.dup(2)
        os.dup2(f.fileno(), 2)
        try:
            fn()
        finally:
            sys.stderr.flush()
            os.dup2(old, 2)
            os.close(old)
        f.seek(0)
        return [x for x in re.split(r"[\r\n]+", f.read().decode("utf-8", "replace")) if x]


def replay(kind: str, options: dict, lines: list[str], film_s: float = 7200.0, times=None, cmd=None) -> Progress:
    p = Progress(kind, options, cmd=cmd, times=times)
    p.film_s, seen = film_s, []
    p.begin(0)
    for i, ln in enumerate(lines, 1):
        p.feed(ln, i * 30.0)
        seen.append(p.percent(i * 30.0))
        assert sum(s.state == "running" for s in p.steps) <= 1, ln
    assert seen == sorted(seen), "the percentage went backwards"
    p.now = len(lines) * 30.0
    p.open_at_end = [s.id for s in p.steps if s.state in ("running", "waiting")]
    p.end(p.now, ok=True)
    return p


def steps(p: Progress) -> dict[str, tuple[str, str | None]]:
    return {s.id: (s.state, s.result) for s in p.steps}


@unittest.skipUnless(HAVE_FFMPEG, "ffmpeg not available")
class AnalysisLines(test_reuse.ReuseTests):
    """The real analysis with faked ears (see test_reuse)."""
    OPT = {"no_nudity": True, "scenes": False, "crude": True, "thorough": True}

    def log(self, *flags) -> list[str]:
        a = cli.build_parser().parse_args(["analyze", str(self.film), "--no-nudity", "--no-scenes", "--no-llm", "--overwrite",
                                           "--wordlist", str(self.words), "--review-dir", str(self.dir / "r"),
                                           "--work-dir", str(self.dir / "r"), "--thorough", *flags])
        return captured(lambda: cli.analyze_one(self.film, a))

    def test_first_kept_sound_and_saved_transcript(self) -> None:
        with mock.patch.dict(os.environ, {"CLEANFILTER_AUDIO_CACHE_GB": "5", "CLEANFILTER_AUDIO_CACHE_DIR": str(self.dir / "c")}):
            first = replay("analyze", self.OPT, self.log())
            kept = replay("analyze", self.OPT, self.log("--transcribe-again"))
            saved = replay("analyze", self.OPT, self.log())
            self.words.write_text(test_reuse.LIST.replace("crap\n", "crap\numbrella\n"))
            shutil.rmtree(self.dir / "c")
            word = replay("analyze", self.OPT, self.log())     # one word to time, and the sound is gone
        for p in (first, kept, saved, word):
            self.assertEqual(p.open_at_end, [], "the last line did not end the last step")
            self.assertRegex(steps(p)["timing"][1], r"^\d+ mutes")
            self.assertRegex(steps(p)["crude"][1], r"^\d+ lines?, \d+ muted$")
            self.assertRegex(steps(p)["finish"][1], r"^\d+ items to review$")
        self.assertEqual(steps(first)["sound"], ("done", None))
        self.assertEqual(steps(kept)["sound"], ("done", KEPT))
        for p in (saved, word):
            self.assertEqual([steps(p)[k][0] for k in ("sound", "listen", "dialogue")], ["skipped"] * 3)
        self.assertTrue(steps(saved)["timing"][1].endswith("; places kept from the last analysis"))
        self.assertNotIn("kept", steps(word)["timing"][1])
        learned = {}
        for name, p in (("first", first), ("kept", kept), ("saved", saved)):
            p.learn(t := StepTimes())
            learned[name] = set(t.rates)
        self.assertIn("sound", learned["first"])
        self.assertNotIn("sound", learned["kept"])
        self.assertEqual(learned["saved"], set())


for _name in [n for n in dir(test_reuse.ReuseTests) if n.startswith("test_")]:     # only the setup is wanted here
    setattr(AnalysisLines, _name, None)


@unittest.skipUnless(HAVE_FFMPEG, "ffmpeg not available")
class CheckLines(test_repair_stable.RepairCase):
    """The real mute check and repair with faked ears (see test_repair_stable)."""

    def log(self, fix: bool) -> list[str]:
        a = cli.build_parser().parse_args(["verify", str(self.film), "--review", str(self.review)])
        return captured(lambda: cli._run_verify(self.film, str(self.review), a, fix))

    def test_repair_then_check(self) -> None:
        self.write(test_repair_stable.seg(1, 5.1, 5.6), test_repair_stable.seg(2, 12.0, 12.3),
                   test_repair_stable.seg(3, 19.9, 20.5))
        first = replay("verify", {"fix": True}, self.log(True))
        again = replay("verify", {"fix": True}, self.log(True))
        self.assertEqual((first.open_at_end, again.open_at_end), ([], []))
        self.assertEqual(steps(first)["vsound"], ("done", None))
        self.assertRegex(steps(first)["vclose"][1], r"^\d+ words still heard$")
        self.assertRegex(steps(first)["repair"][1], r"^\d+ repairs, no listed word is heard$")
        self.assertEqual(steps(again), {"vsound": ("done", KEPT), "vlisten": ("done", None),
                                        "vclose": ("done", "no listed word is heard"), "repair": ("skipped", "nothing to repair")})
        again.learn(t := StepTimes())
        self.assertNotIn("vsound", t.rates)

    def test_a_word_in_silence_and_a_failed_close_check(self) -> None:
        self.write(*[test_repair_stable.seg(i, a - .2, b + .2) for i, (a, b, _w) in enumerate(self.SAID, 1)])
        self.ears.dreams = [(12.1, 12.5, "bitch")]
        with mock.patch.object(test_repair_stable.closepass, "whisper_windows", side_effect=RuntimeError("out of memory")):
            lines = self.log(False)
        self.assertTrue([x for x in lines if "listening again to" in x], lines)
        p = replay("verify", {}, lines)
        self.assertEqual((p.open_at_end, steps(p)["vclose"]), ([], ("skipped", "could not run; see the log")))
        self.assertEqual(steps(p)["vlisten"][0], "done")
        p = Progress("verify", {})
        p.film_s = 7200
        p.begin(0)
        for ln in lines[:next(i for i, x in enumerate(lines) if "listening again to" in x) + 1]:
            p.feed(ln, 1)
        p.feed("[whisper-progress] x y 0:01 / 0:02 (1.0/2.0s)", 2)
        self.assertTrue(p.current.detail.startswith("listening again to"), p.current.detail)


# ffmpeg that stops, or takes the whole command down, when it writes the file whose name ends in $STOP_AT
SHIM = """#!/bin/bash
last="${@: -1}"
if [ -n "$STOP_AT" ] && [[ "$last" == *"$STOP_AT" ]]; then
  echo half > "$last"; echo "$last" > "$STOPPED"
  if [ "$HOW" = crash ]; then kill -9 $PPID; exit 1; fi
  sleep 60
fi
exec "$REAL_FFMPEG" "$@"
"""


@unittest.skipUnless(HAVE_FFMPEG and os.name != "nt", "ffmpeg not available")
class RealJob(unittest.TestCase):
    """The real command line in the real queue."""

    def setUp(self) -> None:
        self.d = Path(tempfile.mkdtemp(prefix="cf-real-jobs-"))
        self.addCleanup(shutil.rmtree, self.d, True)
        (self.d / "bin").mkdir()
        shim = self.d / "bin" / "ffmpeg"
        shim.write_text(SHIM)
        shim.chmod(0o755)
        self.stopped = self.d / "stopped"
        env = mock.patch.dict(os.environ, {
            "REAL_FFMPEG": shutil.which("ffmpeg"), "PATH": f"{self.d / 'bin'}{os.pathsep}{os.environ['PATH']}",
            "STOPPED": str(self.stopped), "STOP_AT": "", "HOW": "", "CLEANFILTER_CONFIG": str(self.d / "cfg"),
            "CLEANFILTER_AUDIO_CACHE_DIR": str(self.d / "cache")})
        env.start()
        self.addCleanup(env.stop)
        self.dir = self.d / "Film's [1] (2024)"
        self.dir.mkdir()
        self.film = self.dir / "Film's [1] (2024).mkv"
        srt = self.d / "in.srt"
        srt.write_text("1\n00:00:01,000 --> 00:00:02,000\nWhat the fuck?\n\n2\n00:00:07,000 --> 00:00:08,000\nOh shit.\n")
        subprocess.run([os.environ["REAL_FFMPEG"], "-v", "error", "-nostdin", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=24:d=10",
                        "-f", "lavfi", "-i", "sine=f=300:d=10", "-i", str(srt), "-map", "0:v", "-map", "1:a", "-map", "2:s",
                        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "ac3", "-c:s", "srt",
                        "-metadata:s:a:0", "language=eng", "-metadata:s:s:0", "language=eng", str(self.film)], check=True, timeout=60)
        self.out = self.dir / "Film's [1] (2024) {edition-Clean}.mkv"
        self.rv = self.d / "review.json"
        self.q = J.JobQueue(times_path=self.d / "times.json")
        self.addCleanup(self.q.stop_running)

    def review(self, *segs) -> None:
        self.rv.write_text(json.dumps({"schema": "cleanfilter-review", "version": 1, "status": "approved",
                                       "video": {"name": self.film.name, "duration": 10.0}, "segments": list(segs)}))

    def render(self, **env) -> J.Job:
        with mock.patch.dict(os.environ, env):
            job = self.q.enqueue(kind="render", video_id=str(time.time()), video_path=self.film, expected_output=str(self.out),
                                 options={"verify": False, "verify_fix": False},
                                 cmd=[sys.executable, "-m", "cleanfilter", "render", str(self.film), "--edl", str(self.rv), "--output",
                                      str(self.out), "--encoder", "software", "--sound", "stereo", "--picture", "1080p-sdr", "--overwrite"])
            self.assertTrue(wait_for(lambda: job.status not in ("queued", "running") or self.stopped.exists(), 60), job.logs)
        return job

    def wait(self, job: J.Job, status: str) -> None:
        self.assertTrue(wait_for(lambda: job.status == status, 20), (job.status, job.logs))

    def files(self) -> dict[str, bytes]:
        return {p.name: p.read_bytes() if p.is_file() else b"DIR" for p in self.dir.iterdir()}


class CopiedPicture(RealJob):
    def test_encoded_then_copied(self) -> None:
        with mock.patch("cleanfilter.jobsteps.TIMES_MIN_FILM", 1.0):
            self.review(MUTE, BLANK)
            first = self.render()
            self.wait(first, "done")
            slow = dict(self.q._times.rates)
            self.review(MUTE2, BLANK)
            again = self.render()
            self.wait(again, "done")
        got = {x["id"]: x for x in again.summary()["steps"]}
        self.assertEqual({k: v["state"] for k, v in got.items()}, {"prepare": "done", "encode": "done", "write": "done"})
        self.assertEqual(got["encode"]["result"], "picture copied")
        self.assertEqual(got["write"]["result"], "2 mutes, 1 blanked scene")
        self.assertIsNone(first.summary()["steps"][1]["result"])
        self.assertIn("encode 1080p-sdr", slow)
        self.assertEqual(self.q._times.rates["encode 1080p-sdr"], slow["encode 1080p-sdr"], "a copy was taken for an encode")
        self.assertIn("copy", self.q._times.rates)
        self.review(MUTE2, {**BLANK, "end": 4.5})
        third = self.render()
        self.wait(third, "done")
        self.assertEqual(third.summary()["steps"][1]["result"], "picture made again: the blanked scenes changed")
        slow = dict(self.q._times.rates)
        self.review(MUTE2)      # nothing to do on this small SDR picture: the film's own is copied
        with mock.patch("cleanfilter.jobsteps.TIMES_MIN_FILM", 1.0):
            fourth = self.render()
            self.wait(fourth, "done")
        self.assertEqual(fourth.summary()["steps"][1]["result"], "picture copied")
        self.assertEqual(self.q._times.rates["encode 1080p-sdr"], slow["encode 1080p-sdr"])


class StoppedRender(RealJob):
    def stop_at(self, name: str, how: str) -> None:
        self.review(MUTE, BLANK)
        self.wait(self.render(), "done")
        before = self.files()
        self.assertEqual(len(before), 2)
        for segs in ((MUTE2, BLANK), (MUTE2, {**BLANK, "end": 4.5})):     # the picture copied, and encoded again
            self.review(*segs)
            self.stopped.unlink(missing_ok=True)
            job = self.render(STOP_AT=name, HOW=how)
            self.assertTrue(self.stopped.exists(), job.logs)
            if how == "cancel":
                self.assertIn("cleanfilter-", "".join(self.files()))
                self.q.cancel(job.id)
            self.wait(job, "cancelled" if how == "cancel" else "error")
            self.assertEqual(self.files(), before)

    def test_cancel_in_the_main_pass(self) -> None:
        self.stop_at("main.mkv", "cancel")

    def test_cancel_while_the_subtitles_are_added(self) -> None:
        self.stop_at("done.mkv", "cancel")

    def test_crash_in_the_main_pass(self) -> None:
        self.stop_at("main.mkv", "crash")

    def test_crash_while_the_subtitles_are_added(self) -> None:
        self.stop_at("done.mkv", "crash")


class StoppedDecode(RealJob):
    def test_cancel_and_crash_while_the_sound_is_decoded(self) -> None:
        self.review(MUTE)
        cache = self.d / "cache"
        other = cache / ("tmp-" + "a" * 20)     # another process is writing this one
        other.mkdir(parents=True)
        (other / "all.s16").write_bytes(b"theirs")
        kept = cache / f"audio-{'b' * 20}-t0"
        kept.mkdir()
        for how in ("cancel", "crash"):
            self.stopped.unlink(missing_ok=True)
            with mock.patch.dict(os.environ, {"STOP_AT": "mix.wav", "HOW": how}):
                job = self.q.enqueue(kind="verify", video_id=how, video_path=self.film,
                                     cmd=[sys.executable, "-m", "cleanfilter", "verify", str(self.film), "--review", str(self.rv)])
                self.assertTrue(wait_for(self.stopped.exists, 60), job.logs)
            mine = Path(self.stopped.read_text().strip()).parent
            self.assertEqual(mine.parent, cache)
            self.assertTrue(mine.name.startswith(f"tmp-{job.id}"))
            if how == "cancel":
                self.assertTrue(mine.exists())
                self.q.cancel(job.id)
            self.wait(job, "cancelled" if how == "cancel" else "error")
            self.assertEqual(sorted(p.name for p in cache.iterdir()), sorted([other.name, kept.name]))
            self.assertEqual((other / "all.s16").read_bytes(), b"theirs")


class RecordedLogs(unittest.TestCase):
    """Complete logs of real runs on the synthetic clip: Whisper small, NudeNet, SigLIP and ffmpeg on a CPU, a stand-in
    language model. no-aligner: the word aligner could not be downloaded, so the film was listened to again."""
    SKIP = "used what was heard last time"
    LANGUAGE = {"listen": ("done", None), "dialogue": ("done", None), "timing": ("done", "6 mutes"),
                "crude": ("done", "0 lines, 0 muted"), "finish": ("done", "6 items to review")}
    PICTURES = {"sound": ("done", None), "nudity": ("done", "0 finds"), "confirm": ("skipped", None),
                "scenes": ("done", "0 finds, 0 suggested cuts")}
    CHECK = {"vsound": ("done", KEPT), "vlisten": ("done", "no listed word is heard"), "vclose": ("skipped", None)}

    def test_every_step_ends_as_it_did(self) -> None:
        some = {"no_nudity": True, "scenes": False}
        for name, kind, opt, want in (
                ("analyze-first", "analyze", {}, {**self.LANGUAGE, **self.PICTURES}),
                ("analyze-no-aligner", "analyze", {}, {**self.LANGUAGE, **self.PICTURES}),
                ("analyze-kept-sound", "analyze", some, {**self.LANGUAGE, "sound": ("done", KEPT)}),
                ("analyze-saved-transcript", "analyze", some, {
                    **self.LANGUAGE, **{k: ("skipped", self.SKIP) for k in ("sound", "listen", "dialogue")},
                    "timing": ("done", "6 mutes; places kept from the last analysis")}),
                ("check-mutes", "verify", {}, self.CHECK),
                ("render-first", "render", {}, {**self.CHECK, "repair": ("skipped", "nothing to repair"), "prepare": ("done", None),
                                                "encode": ("done", "picture copied"), "write": ("done", "6 mutes")})):
            with self.subTest(name):
                p = replay(kind, opt, (LOGS / f"{name}.log").read_text(encoding="utf-8").splitlines(), 35.0)
                self.assertEqual((steps(p), p.open_at_end), (want, []))

    def test_lines_the_live_tests_do_not_print_are_still_in_the_program(self) -> None:
        for name, texts in {
                "nudity.py": ["[nudity-start] ", "[nudity-progress] {n_frames}/", "[nudity-confirm] {gi + 1}/{len(groups)}", "[nudity-download] "],
                "scenes.py": ["[scenes-progress] ", "[scenes] loading model", "[scenes] reading subtitles", "[scenes] downloading model"],
                "cli.py": ["[nudity] {video.name}: {len(nud['segments'])} segments from", "[scenes] {video.name}: {len(sc['segments'])} segments ",
                           "suggested cuts) ", "[crude] WARNING: crude-line detection failed", "[verify] could not run: "],
                "whispercpp.py": ["[whisper-progress] {self.backend} {self.model} "],
                "render.py": ["[render] the GPU decode / tone-map route failed"]}.items():
            src = (SRC / name).read_text(encoding="utf-8")
            for t in texts:
                self.assertIn(t, src, f"{name}: jobsteps.py reads this line")

    def test_the_encoder_does_not_flood_the_log(self) -> None:
        q, job = J.JobQueue(), J.Job(id="1", kind="render", video_id="v", video_path="v", video_name="v", cmd=[])
        for ln in (LOGS / "render-first.log").read_text(encoding="utf-8").splitlines():
            q._append_log(job, ln)
        self.assertEqual(len([x for x in job.logs if "bitrate=" in x]), 1)


class CacheNames(unittest.TestCase):
    def test_a_job_id_never_makes_a_name_the_cache_does_not_know(self) -> None:
        for job in ("0123456789", "", "../../etc", "zz", "a" * 40):
            with mock.patch.dict(os.environ, {audiocache.JOB_ENV: job}):
                self.assertTrue(audiocache._OURS.fullmatch(f"tmp-{audiocache._token()}"), job)
                self.assertNotEqual(audiocache._token(), audiocache._token())


if __name__ == "__main__":
    unittest.main()
